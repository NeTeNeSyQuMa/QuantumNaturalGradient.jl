"""
    AdaptiveEuler(; lr=0.05, shift=1e-4)

Euler integrator for imaginary-time evolution (energy minimization) that sets the regularization of the natural gradient
by itself in every step:

    evolve(Oks_and_Eks, θ; integrator=AdaptiveEuler())

The `solver` keyword of `evolve` is not used with this integrator.

1. **The PEPS sets the unit of all parameters.** The parameters of a PEPS and those of its trial state form two blocks. All
   log-derivatives are divided by the square root of the largest eigenvalue of the metric of the PEPS. The step is scaled
   back at the end. The trial state must not set the unit, for two reasons. Its log-derivatives grow like `1 / gap` if its
   gap gets small, and a regularization relative to them freezes the PEPS. If they are small instead, a regularization of
   the trial state relative to them is too weak: most sets of samples miss the rare configurations that dominate the
   metric, and the optimization can come to rest above the minimum. A single block sets its own unit.
2. **A small shift.** In these units the largest eigenvalue of the PEPS is 1, and `shift` is added to the metric.
   Directions far above it move with their natural gradient. Directions far below it hardly change the state. They move
   slowly, so that their noise is not amplified. The shift does not depend on the unit of the energy, nor on a common
   factor of all parameters of the PEPS. It does depend on such a factor of the parameters of the trial state.
3. **No jump.** The function that returns the samples can refuse a step (see below). The step is then computed again
   from the same samples, with a shift that is `√10` times larger for the last block, until it is allowed. If no shift
   helps, this block does not move in this step, and a warning says so. The next step starts with `shift` again.
   A Gutzwiller projected Gaussian state of QuantumNaturalfPEPS refuses a step in which a filled and an empty level of
   its Hamiltonian could cross, because it would jump to an orthogonal state there. A shorter step in the same
   direction would not help: it only creeps up to the crossing. An unprojected Gaussian state has the same crossings,
   but it does not refuse a step: there a jump is still possible.

# Keywords
- `lr = 0.05`: the step size, the default of `Euler`.
- `shift = 1e-4`: the regularization in units of the largest eigenvalue of the PEPS, larger than 0. Measured on the
  Heisenberg model with 2×4 sites and 500 samples: half and twice this value only change the speed. Without sampling
  noise (all configurations with their weights) the optimization still converges, but the shift slows down the last
  digits.

# What the result of `Oks_and_Eks` may contain for this integrator
Without these entries there is one block, and every step is allowed.
- `:nr_trial_parameters`: the number of parameters at the end of `θ` that form the last block.
- `:step_is_allowed`: a function of the change of `θ` that returns `true` or `false`.

If an energy, a log-derivative or the step is not finite, an error is thrown and `θ` stays as it was before the step.
If the last block is the only one and its steps are refused again and again, the step can get so small that `evolve` ends
through its `gradtol`. `gradtol=0` switches this off.
"""
mutable struct AdaptiveEuler <: AbstractIntegrator
    lr::Float64
    step::Integer
    shift::Float64
    function AdaptiveEuler(; lr=0.05, shift=1e-4)
        shift > 0 || throw(ArgumentError("shift must be larger than 0"))
        return new(lr, 0, shift)
    end
end

# The columns of the log-derivatives that belong to the same block, for a vector θ whose last `nr_trial` entries are the
# parameters of the trial state
function parameter_blocks(ng::NaturalGradient, nr_trial::Integer)
    n = ng.real_and_imaginary ? nr_parameters(ng.J) ÷ 2 : nr_parameters(ng.J)
    blocks = filter(!isempty, [1:n-nr_trial, n-nr_trial+1:n])
    # real_problem has first the real parts of all parameters, then their imaginary parts
    return ng.real_and_imaginary ? [[block; block .+ n] for block in blocks] : blocks
end

# the log-derivatives of one block; as the drivers of QuantumNaturalfPEPS store them (transposed) without a copy
block_columns(O::AbstractMatrix, block) = O[:, block]
block_columns(O::Transpose, block::UnitRange) = transpose(view(transpose(O), block, :))

# The rows of the log-derivatives and of the local energies, one for every different sample. A small system draws the same
# configuration many times. The rows of equal samples differ only by the root of their weights, so the first one times
# √(sum of the weights / its weight) gives the same metric and the same force. Samples are equal here if the configuration
# and the local energy are. If all entries of `:samples` are equal, they can be a placeholder like `zeros(Int, sample_nr)`
# that says nothing about the configurations: nothing is merged then.
function merged_rows(ng::NaturalGradient)
    O, E, N = centered(ng.J), centered(ng.Es), nr_samples(ng.Es)
    samples = ng.samples isa AbstractMatrix ? eachrow(ng.samples) : ng.samples
    samples isa AbstractVector && length(samples) == N || return O, E
    allequal(samples) && return O, E
    weights = something(ng.importance_weights, ones(N))
    equal = Dict{Any,Vector{Int}}()
    for i in 1:N # E has the N real parts and then the N imaginary parts in the real problem of `real_problem`
        weights[i] > 0 && push!(get!(equal, (samples[i], round.(E[i:N:end] ./ sqrt(weights[i]); sigdigits=10)), Int[]), i)
    end
    length(equal) == N && return O, E
    groups = sort!(collect(values(equal)); by=first)
    rows = [first(group) + part for part in 0:N:length(E)-1 for group in groups]
    factors = repeat([sqrt(sum(weights[group]) / weights[first(group)]) for group in groups], length(E) ÷ N)
    return factors .* O[rows, :], factors .* E[rows]
end

# Returns the function weight -> θdot of point 1 and 2 of the docstring. The shift of the last block is shift / weight; with
# the weight 0 this block does not move. The products of the log-derivatives O are built once for all weights.
# With the metric S, the force F and d = 1 / (largest eigenvalue of the PEPS, the first block):
#     θdot = -√d (√d S √d + shift)⁻¹ √d F = -d O† (O d O† + shift)⁻¹ E
# The second form has one row and column per different sample and is used if there are fewer of them than parameters.
function block_natural_gradient(ng::NaturalGradient, blocks, shift::Real)
    (O, E), P = merged_rows(ng), nr_parameters(ng.J)
    fewer_samples = size(O, 1) < P
    if fewer_samples
        products = [dense_T(block_columns(O, block)) for block in blocks]
    else
        S, F = dense_S(ng.J), get_gradient(ng) ./ 2
        products = [S[block, block] for block in blocks]
    end
    largest = [eigmax(Hermitian(product)) for product in products]
    return function (weight)
        # Log-derivatives that vary by less than 1e-12 are rounding: this block does not change the state and does not move.
        moves = largest .> 1e-24 * (fewer_samples ? nr_samples(ng.J) : 1)
        d_block = any(moves) ? moves ./ largest[findfirst(moves)] : zeros(length(largest))
        d_block[end] *= weight
        d = zeros(P)
        for (block, value) in zip(blocks, d_block)
            d[block] .= value
        end
        fewer_samples && return -d .* (O' * (cholesky(Hermitian(sum(d_block .* products) + shift * I)) \ E))
        return -sqrt.(d) .* (cholesky(Hermitian(sqrt.(d) .* S .* sqrt.(d)' + shift * I)) \ (sqrt.(d) .* F))
    end
end

function (integrator::AdaptiveEuler)(θ::ParameterTypes, Oks_and_Eks_, mode::String="IMAG"; solver=nothing, timer=TimerOutput(), kwargs...)
    mode == "IMAG" || throw(ArgumentError("AdaptiveEuler is for imaginary time only"))

    ng = NaturalGradient_timeit_wrapper(θ, Oks_and_Eks_; timer, kwargs...)
    isfinite(mean(ng.Es)) && all(isfinite, centered(ng.J)) ||
        error("AdaptiveEuler: an energy or a log-derivative is not finite after $(integrator.step) steps")
    step_is_allowed = get(ng.saved_properties, :step_is_allowed, _ -> true)

    @timeit timer "solver" begin
        blocks = parameter_blocks(ng, get(ng.saved_properties, :nr_trial_parameters, 0))
        natural_gradient = block_natural_gradient(ng, blocks, integrator.shift)
        local θdot
        for weight in [exp10.(0:-0.5:-16); 0.0] # ends at the latest with the weight 0: the last block does not move
            weight == 0 && @warn "AdaptiveEuler: every step of the last block of parameters was refused, it does not move in step $(integrator.step + 1)"
            ng.θdot = natural_gradient(weight)
            θdot = get_θdot(ng; θtype=eltype(θ))
            all(isfinite, θdot) || error("AdaptiveEuler: the step is not finite after $(integrator.step) steps")
            step_is_allowed(integrator.lr .* θdot) && break
        end
        tdvp_error!(ng)
    end

    θ .+= integrator.lr .* θdot
    integrator.step += 1
    return θ, ng
end
