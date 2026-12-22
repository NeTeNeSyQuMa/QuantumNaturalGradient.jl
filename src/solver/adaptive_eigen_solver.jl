#=
    A solver whose regularization can be adjusted during an optimization, and that reports what it needs for that.
    It is used by the integrator AdaptiveEuler (src/evolve/adaptive_euler.jl), which does the adjusting.

    Notation. The metric S = <O† O>_c is treated in its eigen-directions k, with the eigenvalue λ_k and the force ρ_k
    along k (the eigenbasis of the equations (4), (5) of Schmitt and Heyl, https://arxiv.org/abs/1912.08828).
    The natural gradient moves along k by -ρ_k / λ_k. In imaginary time this lowers the energy at the rate

        dE/dt = -2 Σ_k a_k²,        a_k² = |ρ_k|² / λ_k.

    The solver multiplies the movement along each direction by a factor between 0 and 1, the product of
    - the regularization: a cut-off or a shift, relative to the largest eigenvalue λ_max,
    - with sampling noise, a factor from the signal-to-noise ratio of the force ρ_k (`filter_noise`).
=#

"""
    AdaptiveEigenSolver(; regularization=:cutoff, strength=1e-6, sampling_noise=true, snr_tolerance=2.0,
                          filter_noise=false, null_tolerance=1e-13)

Solver for the natural gradient by an eigendecomposition, like [`EigenSolver`](@ref), with a regularization that
[`AdaptiveEuler`](@ref) adjusts during the optimization. With the integrators that call `solver(ng)` (`Euler`,
`RK4`, ...) it keeps its start values. It has no method `solver(M, v)`, which the averaging integrators need.

# Keywords
- `regularization`: `:cutoff` or `:shift`.
  - `:cutoff` is the soft cut of `EigenSolver`: the direction `k` gets the factor `1 / (1 + (strength λ_max / λ_k)^6)`
    (the power 6 is that of `EigenSolver` and of Eq. (28) of Schmitt and Reh, see below).
    Directions far below the cut-off do not move at all.
  - `:shift` adds `strength λ_max` to the metric: the factor is `λ_k / (λ_k + strength λ_max)`. Directions far below
    the shift still move, as in a plain gradient step.
- `strength`: the cut-off or the shift, relative to the largest eigenvalue of the metric. The default `1e-6` is the
  cut-off that `evolve` uses by default. `AdaptiveEuler` changes this field.
- `sampling_noise`: `true` if the energies and log-derivatives come from samples. `false` if they are exact
  expectation values (all configurations with their weights): there is then no noise to guard against.
- `snr_tolerance`: with sampling noise, the signal-to-noise ratio of the force along a direction from which on the
  force counts as a clear signal. The direction `k` gets the weight `s_k = 1 / (1 + (snr_tolerance / SNR_k)^6)` of
  Schmitt and Reh, https://arxiv.org/abs/2108.03409, Eq. (29), with `SNR_k = sqrt(N / (1 + Var(H) / a_k²))` of
  Schmitt and Heyl, https://arxiv.org/abs/1912.08828, Eq. (6); `N` is the effective number of samples. At the default 2
  the force is twice its standard error. The weights enter `lost_share`, and with `filter_noise=true` the step.
- `filter_noise`: if `true` and with sampling noise, the movement along each direction is also multiplied by `s_k`,
  so directions without a clear signal hardly move. The default is `false`: the measurements do not show a gain
  in every run. On the Heisenberg model of QuantumNaturalfPEPS with 500 samples the filter gave the lower energy
  on 3×4 sites (one seed, PEPS and trial state optimized together: 0.026 above the ground state energy after 150
  steps, against 0.035 for the best fixed cut-off) and the higher one on 2×4 sites (one seed of the test there:
  0.0027 against 0.0017 without the filter). A filter is a cut: as the forces get weak against their noise fewer
  directions pass, and the optimization can stop moving above its optimum. The filter does not replace the
  cut-off: with the cut-off 1e-10 the first steps destroyed the state. Letting the directions with a large
  eigenvalue move in full whatever their signal was also tried and made the energy worse (2×4 and 3×4 sites).
- `null_tolerance`: directions with `λ_k <= null_tolerance λ_max` are rounding noise of the eigendecomposition and
  never move. `1e-13` is the value that `EigenSolver` uses for this.

After a call the solver holds, for the natural gradient it was called with:
- `lost_share`: the part of the energy decrease that the cut-off or shift removes, `Σ_k s_k (1 - r_k) a_k² / Σ_k s_k a_k²`
  with the factor `r_k` of the regularization and the weight `s_k` (1 without sampling noise).
- `removed_rate`: the same part as a rate of the energy, `2 Σ_k s_k (1 - r_k) a_k²`.
- `predicted_rate`: the rate `dE/dt` of the step it returned, `-2 Σ_k f_k a_k²` with the factor `f_k` of the step
  (for real parameters with complex log-derivatives the step is the real part and this number is too large).
- `directions_used`: the number of directions that move with more than half of their natural gradient.
"""
mutable struct AdaptiveEigenSolver <: AbstractSolver
    regularization::Symbol
    strength::Float64
    sampling_noise::Bool
    snr_tolerance::Float64
    filter_noise::Bool
    null_tolerance::Float64
    decomposition
    decomposed_ng                 # the natural gradient that `decomposition` belongs to
    lost_share::Float64
    removed_rate::Float64
    predicted_rate::Float64
    directions_used::Int

    function AdaptiveEigenSolver(; regularization::Symbol=:cutoff, strength::Real=1e-6, sampling_noise::Bool=true,
                                 snr_tolerance::Real=2.0, filter_noise::Bool=false, null_tolerance::Real=1e-13)
        regularization in (:cutoff, :shift) || throw(ArgumentError("regularization must be :cutoff or :shift, got :$regularization"))
        strength >= 0 || throw(ArgumentError("strength must not be negative, got $strength"))
        snr_tolerance >= 0 || throw(ArgumentError("snr_tolerance must not be negative, got $snr_tolerance"))
        return new(regularization, strength, sampling_noise, snr_tolerance, filter_noise, null_tolerance, nothing, nothing, NaN, NaN, NaN, 0)
    end
end

"""
    metric_decomposition(ng::NaturalGradient; method=:auto, null_tolerance=1e-13)

The eigen-directions of the metric of `ng` and what the natural gradient does along each of them. As in the other
solvers, the metric `S = O† O / N` (one row and column per parameter) is diagonalized if there are at least as many
samples as parameters, and else `T = O O†` (one row and column per sample), which has the same non-zero eigenvalues
up to the factor `N`. `method` forces one of the two with `:S` or `:T`.

Returns a named tuple: `λ` the eigenvalues of the metric, `rate` the `a_k² = |ρ_k|² / λ_k`, `movement` the
coefficients of the natural gradient in the basis `vectors` (for `:S` these are the `ρ_k / λ_k` in parameter space;
for `:T` the vectors live in sample space and `O†` maps the result to the parameters), `variance` the variance of
the energy, `N` the effective number of
samples, `route` (`:S` or `:T`) and `present`, which is `false` for the directions with `λ_k <= null_tolerance λ_max`.
These get the rate and the movement 0.
"""
function metric_decomposition(ng::NaturalGradient; method=:auto, null_tolerance=1e-13)
    N = nr_samples(ng.J)
    energies = centered(ng.Es)
    variance = real(sum(abs2, energies)) / N
    N_effective = weight_effective_sample_nr(ng.Es)
    route = method === :T || (method === :auto && N < nr_parameters(ng.J)) ? :T : :S
    if route === :T
        eig = eigen(Hermitian(dense_T(ng.J)))
        forces = eig.vectors' * energies # these are sqrt(N) ρ_k / sqrt(λ_k)
        λ = eig.values ./ N
        rate = abs2.(forces) ./ N
    else
        eig = eigen(Hermitian(dense_S(ng.J)))
        forces = eig.vectors' * (get_gradient(ng) ./ 2) # these are the ρ_k
        λ = eig.values
        rate = abs2.(forces) ./ max.(λ, floatmin(Float64))
    end
    movement = forces ./ max.(eig.values, floatmin(Float64))
    present = λ .> null_tolerance * maximum(λ)
    rate[.!present] .= 0
    movement[.!present] .= 0
    return (; route, λ, rate, movement, present, vectors=eig.vectors, variance, N=N_effective)
end

# the power of the soft cuts: that of EigenSolver, and of Eq. (28) and (29) of https://arxiv.org/abs/2108.03409
const SOFT_CUT_POWER = 6

# the factor of the cut-off or of the shift for every direction
function regularization_factors(solver::AdaptiveEigenSolver, decomposition)
    λ = decomposition.λ
    λ_max = maximum(λ)
    if solver.regularization == :cutoff
        return [present ? 1 / (1 + (solver.strength * λ_max / l)^SOFT_CUT_POWER) : 0.0 for (l, present) in zip(λ, decomposition.present)]
    end
    return [present ? l / (l + solver.strength * λ_max) : 0.0 for (l, present) in zip(λ, decomposition.present)]
end

# the weight of the signal-to-noise ratio for every direction; 1 without noise or with snr_tolerance = 0
function signal_weights(solver::AdaptiveEigenSolver, decomposition)
    if !solver.sampling_noise || solver.snr_tolerance == 0
        return Float64.(decomposition.present)
    end
    snr = [sqrt(decomposition.N / (1 + decomposition.variance / max(rate, floatmin(Float64)))) for rate in decomposition.rate]
    return decomposition.present ./ (1 .+ (solver.snr_tolerance ./ snr) .^ SOFT_CUT_POWER)
end

"""
    apply_regularization!(solver::AdaptiveEigenSolver, ng::NaturalGradient; method=:auto, compute_error=true)

Write the step `θdot` into `ng` with the present `strength` of the solver. The eigendecomposition is computed only
if the solver does not hold the one of this `ng` yet. So a second call for the same `ng` is cheap: `AdaptiveEuler`
uses it to repeat a step with a changed regularization.
"""
function apply_regularization!(solver::AdaptiveEigenSolver, ng::NaturalGradient; method=:auto, compute_error=true)
    if solver.decomposed_ng !== ng
        solver.decomposition = metric_decomposition(ng; method, null_tolerance=solver.null_tolerance)
        solver.decomposed_ng = ng
    end
    d = solver.decomposition
    regularized = regularization_factors(solver, d)
    signal = signal_weights(solver, d)
    factors = solver.filter_noise ? regularized .* signal : regularized
    step = d.vectors * (factors .* d.movement)
    ng.θdot = d.route === :T ? -(centered(ng.J)' * step) : -step

    solver.predicted_rate = -2 * sum(factors .* d.rate)
    solver.removed_rate = 2 * sum(signal .* (1 .- regularized) .* d.rate)
    solver.lost_share = solver.removed_rate / max(2 * sum(signal .* d.rate), floatmin(Float64))
    solver.directions_used = count(>(0.5), factors)
    if compute_error
        tdvp_error!(ng)
    end
    return ng
end

function (solver::AdaptiveEigenSolver)(ng::NaturalGradient; method=:auto, compute_error=true, kwargs...)
    solver.decomposed_ng = nothing # always a new decomposition here, as the other solvers do
    return apply_regularization!(solver, ng; method, compute_error)
end
