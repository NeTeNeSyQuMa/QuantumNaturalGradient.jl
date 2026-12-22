"""
    AdaptiveEuler(; lr=0.05, solver=AdaptiveEigenSolver(), kwargs...)

Euler integrator for imaginary-time evolution (energy minimization) that adjusts its step size and the
regularization of the natural gradient during the optimization. It is only used if it is passed on purpose:

    evolve(Oks_and_Eks, θ; integrator=AdaptiveEuler())

It holds its own solver, an [`AdaptiveEigenSolver`](@ref), and adjusts that one. The `solver` keyword of `evolve`
is not used with this integrator. The parameters must be a vector of numbers.

One call is one iteration of `evolve`. It takes a step from the last accepted parameters, computes the energy and
the log-derivatives there, and accepts or rejects the step. It returns the accepted parameters with their energy,
so the parameters and the energy that `evolve` returns belong together. The first call of an optimization also
computes the energy at the start parameters.

1. **Guard on the step.** If the energy after a step is higher than before, the step is rejected and the next call
   repeats it with a more careful setting: half the step size (`lr_decrease`) for `:cutoff`, a stronger shift for
   `:shift`. With sampling noise "higher" means by more than `rise_tolerance` standard errors of the difference of
   the two energies. With sampling noise and `:cutoff`, a second rejection within `window` accepted steps also
   multiplies the cut-off by `strength_factor`: if half the step size did not end the rejections, the noise along
   the directions with small eigenvalues is a likely cause, and only the cut-off removes that. Nothing bounds the
   cut-off from above.
   A warning from the Haldane-Shastry test of QuantumNaturalfPEPS (14 hoppings, 500 samples, 60 steps of size 0.2):
   there `Euler` with a fixed cut-off of 1e-6 or 1e-3 ends within 1e-4 of the exact energy for five seeds of five.
   This integrator rejected five or more steps in two of the five seeds and ended 1e-3 and 1e-2 above, with the
   cut-off raised to 1e-2. With rejections that only halve the step it was worse (three seeds 0.04 to 0.06 above,
   step size a hundred times smaller at the end), and with a cut-off that is raised and never lowered as well.
   Why the guard rejects so often there is not understood.
   A step is also rejected if the energies and log-derivatives cannot be computed at the new parameters (an error
   is thrown, for example because a trial state does not exist there); the error is shown as a warning, and
   thrown on after more than `patience` such failures in a row.
   Without sampling noise the repeated step reuses what was computed for the accepted parameters. With sampling
   noise the accepted parameters are sampled again after a rejection: their energy is a single estimate, and if it
   came out too low by chance every step from there would be rejected.
   After `patience` accepted steps in a row the step size grows again by `lr_increase`, up to `largest_lr`.
2. **Regularization without sampling noise.** For `:cutoff`: after `patience` accepted steps in a row, if the
   cut-off removes more than `lost_share_limit` of the energy decrease (`solver.lost_share`), the directions that
   are kept have little left to give, and the cut-off is divided by `strength_factor`. This is only done while the
   removed decrease of one step is above the rounding of the energy. For `:shift`: the change of the energy is
   compared with the predicted one; if their ratio is above `gain_good` the shift is divided by `strength_factor`,
   below `gain_bad` it is multiplied by it. This too is only done while the predicted change is above the rounding.
   With sampling noise the cut-off or shift is never lowered below its start value. Rejected steps raise it
   (point 1). After `window` accepted steps without a rejection it is divided by `strength_factor` again, step by
   step back to its start value: the noise is largest far from the optimum, so a value that was needed early is
   often too high later, and too high a value freezes the optimization. If a step is rejected within `window`
   steps after such a lowering, the value is raised again and the wait before the next lowering doubles.
3. **Plateau.** The mean energy of the accepted steps of one window is compared with the window before.
   Without sampling noise a window is `window` steps, and the optimization counts as converged if the energy has
   not fallen by more than `exact_tolerance` times its size in `max_halvings` comparisons in a row.
   With sampling noise "fallen" means by more than `fall_tolerance` standard errors of the difference of the two
   means. If the energy has not fallen, `largest_lr` is multiplied by `lr_decrease`. A window is a fixed span of
   imaginary time, `window` steps of the start step size, so after each halving it holds twice as many steps and
   the next comparison is twice as sharp. After `max_halvings` comparisons in a row without a fall the optimization
   counts as converged. With the defaults this takes at least 280 iterations.
   Once converged, no further step is taken: `integrator.converged` is `true`, the returned step is zero, and
   `evolve` stops through its gradient tolerance.

# Keywords
- `lr = 0.05`: start value of the step size, the default of `Euler`.
- `solver = AdaptiveEigenSolver()`: its `strength` is the start value of the cut-off or shift.
- `largest_lr = lr`: the step size never grows above this. The start value is taken as the largest sensible one.
- `smallest_lr = lr / 1024`: ten halvings. If a step is still rejected at this size the step size is not the
  problem, and the regularization is made stronger by `strength_factor` in its place.
- `lr_decrease = 0.5`: factor for the step size after a rejected step (for `:cutoff`), and for `largest_lr` at a
  plateau with sampling noise.
- `lr_increase = 1.25`: factor for the step size after an accepted step, once `patience` steps were accepted in a row.
  Smaller than `1 / lr_decrease`, so that a step size at the edge of stability is not tried again at once.
- `patience = 3`: accepted steps in a row before the step size grows or the cut-off is lowered. One accepted step
  alone can be luck with sampling noise. Also the number of thrown errors in a row that are taken as failed steps.
- `rise_tolerance = 3.0`: with sampling noise, the number of standard errors by which the energy may rise before a
  step is rejected. 3 rejects about one good step in a thousand.
- `fall_tolerance = 1.0`: with sampling noise, the number of standard errors by which the mean energy of a window
  must lie below the one before to count as fallen. At a true plateau one comparison in six still counts as a fall
  by chance, which only delays the halving.
- `exact_tolerance = 1e-12`: without sampling noise, the relative rise of the energy that still counts as rounding,
  and the relative fall below which the energy counts as not falling any more. It is relative to the size of the
  energy, so it does not suit a Hamiltonian whose energy is close to zero.
- `lost_share_limit = 0.9`: without sampling noise, the share of the energy decrease below the cut-off above which
  the cut-off is lowered. At 0.9 the directions that are kept contribute a tenth of what is possible, so they have
  nearly settled. A small value lowers the cut-off while the state is still moving fast, which makes steps fail.
- `strength_factor = 10.0`: factor by which the cut-off or shift is changed in one adjustment.
- `smallest_strength = 1e-10`: the cut-off or shift is not lowered below this. Further down the rounding errors of
  the forces, divided by the eigenvalues, move the parameters along directions that do not change the state.
- `gain_good = 0.75`, `gain_bad = 0.25`: for `:shift` without sampling noise, the ratio of the actual and the
  predicted change of the energy above which the shift is lowered and below which it is raised. These are the
  usual values of the Levenberg-Marquardt method.
- `window = 20`: number of accepted steps, at the start step size, in each of the two groups whose mean energies
  are compared. Also the number of accepted steps within which a second rejection counts as a repeated one, and
  after which a raised cut-off or shift is lowered again.
- `max_halvings = 3`: number of comparisons in a row without a fall of the energy after which the optimization
  counts as converged.

# Fields to read
- `integrator.lr`, `integrator.solver.strength`: the present step size and cut-off or shift.
- `integrator.converged`: `true` once converged.
- `integrator.accepted_θ`: the parameters of the last accepted step, the same that `evolve` returns.
- `integrator.rejected`: the number of rejected steps.

# One integrator, several optimizations
The integrator keeps the state of its optimization. A call with parameters that are not the ones it returned last
is taken as the start of a new optimization: step size and cut-off go back to their start values and the state is
cleared. Two cases it cannot see: a new optimization that starts at exactly the parameters the last one returned
(call [`reset_adaptive_euler!`](@ref) first, or pass a new integrator), and a callback or `transform!` that changes
the parameters between two calls (then every call is taken as a new start, so do not combine the two).
A restart of `evolve` with `misc_restart` does not restore the integrator.

The integrator keeps the samples of the last accepted step, so it holds one set of log-derivatives more in memory
than `Euler`, and the solver keeps the eigenvectors of their metric. The function that returns the energies and
log-derivatives must therefore return a new array in every call, not one buffer that it fills again.
"""
mutable struct AdaptiveEuler <: AbstractIntegrator
    lr::Float64
    step::Integer
    solver::AdaptiveEigenSolver
    largest_lr::Float64
    smallest_lr::Float64
    lr_decrease::Float64
    lr_increase::Float64
    patience::Int
    rise_tolerance::Float64
    fall_tolerance::Float64
    exact_tolerance::Float64
    lost_share_limit::Float64
    strength_factor::Float64
    smallest_strength::Float64
    gain_good::Float64
    gain_bad::Float64
    window::Int
    max_halvings::Int
    # start values, to which a new optimization goes back
    start_lr::Float64
    start_largest_lr::Float64
    start_strength::Float64
    # state of the optimization
    converged::Bool
    rejected::Int
    accepted_in_a_row::Int
    accepted_since_rejection::Int    # accepted steps since the last rejected one, or since the cut-off was lowered again
    recovery_wait::Int               # with noise: accepted steps without a rejection before a raised cut-off is lowered again
    lowered_since_rejection::Bool
    failures_in_a_row::Int
    accepted_θ
    accepted_ng
    accepted_energy::Float64
    accepted_energy_error::Float64
    predicted_change::Float64
    energies::Vector{Float64}        # energies of the accepted steps
    energy_errors::Vector{Float64}   # their standard errors
    compared_from::Int               # accepted steps before this one are not compared any more
    compared_until::Int              # number of accepted steps at the last comparison of two windows
    comparisons_without_fall::Int

    function AdaptiveEuler(; lr::Real=0.05, solver::AdaptiveEigenSolver=AdaptiveEigenSolver(),
                           largest_lr::Real=lr, smallest_lr::Real=lr / 1024, lr_decrease::Real=0.5, lr_increase::Real=1.25,
                           patience::Integer=3, rise_tolerance::Real=3.0, fall_tolerance::Real=1.0, exact_tolerance::Real=1e-12,
                           lost_share_limit::Real=0.9, strength_factor::Real=10.0, smallest_strength::Real=1e-10,
                           gain_good::Real=0.75, gain_bad::Real=0.25, window::Integer=20, max_halvings::Integer=3)
        0 < smallest_lr <= lr <= largest_lr || throw(ArgumentError("needed: 0 < smallest_lr <= lr <= largest_lr, got smallest_lr=$smallest_lr, lr=$lr, largest_lr=$largest_lr"))
        0 < lr_decrease < 1 < lr_increase || throw(ArgumentError("lr_decrease must lie between 0 and 1 and lr_increase above 1"))
        strength_factor > 1 || throw(ArgumentError("strength_factor must be larger than 1, got $strength_factor"))
        patience >= 1 && window >= 1 && max_halvings >= 1 || throw(ArgumentError("patience, window and max_halvings must be at least 1"))
        gain_bad < gain_good || throw(ArgumentError("gain_bad must be smaller than gain_good, got $gain_bad and $gain_good"))
        integrator = new(lr, 0, solver, largest_lr, smallest_lr, lr_decrease, lr_increase, patience, rise_tolerance, fall_tolerance,
                         exact_tolerance, lost_share_limit, strength_factor, smallest_strength, gain_good, gain_bad, window, max_halvings,
                         lr, largest_lr, solver.strength)
        return reset_adaptive_euler!(integrator)
    end
end

"""
    reset_adaptive_euler!(integrator::AdaptiveEuler)

Put the integrator back to the start of an optimization: the step size and the cut-off or shift of its solver get
their start values, and what it remembers of the last optimization is cleared.
"""
function reset_adaptive_euler!(integrator::AdaptiveEuler)
    integrator.lr = integrator.start_lr
    integrator.largest_lr = integrator.start_largest_lr
    integrator.solver.strength = integrator.start_strength
    integrator.solver.decomposition = nothing
    integrator.solver.decomposed_ng = nothing
    integrator.converged = false
    integrator.rejected = 0
    integrator.accepted_in_a_row = 0
    integrator.accepted_since_rejection = integrator.window # so that the first rejection does not count as a repeated one
    integrator.recovery_wait = integrator.window
    integrator.lowered_since_rejection = false
    integrator.failures_in_a_row = 0
    integrator.accepted_θ = nothing
    integrator.accepted_ng = nothing
    integrator.accepted_energy = NaN
    integrator.accepted_energy_error = NaN
    integrator.predicted_change = NaN
    integrator.energies = Float64[]
    integrator.energy_errors = Float64[]
    integrator.compared_from = 0
    integrator.compared_until = 0
    integrator.comparisons_without_fall = 0
    return integrator
end

# true if the energy rose by more than what counts as noise or rounding
function energy_rose(integrator::AdaptiveEuler, energy, energy_error)
    if integrator.solver.sampling_noise
        allowed = integrator.rise_tolerance * hypot(energy_error, integrator.accepted_energy_error)
    else
        allowed = integrator.exact_tolerance * abs(integrator.accepted_energy)
    end
    return !(energy - integrator.accepted_energy <= allowed) # written this way so that NaN counts as a rise
end

# a step was rejected: a more careful setting for its repetition
function make_more_careful!(integrator::AdaptiveEuler)
    solver = integrator.solver
    # with sampling noise: a second rejection within one window of accepted steps
    repeated = solver.sampling_noise && integrator.accepted_since_rejection < integrator.window
    if repeated && integrator.lowered_since_rejection
        integrator.recovery_wait *= 2 # the lower value was rejected: wait longer before the next try
    end
    integrator.lowered_since_rejection = false
    integrator.accepted_since_rejection = 0
    if solver.regularization == :cutoff && integrator.lr * integrator.lr_decrease >= integrator.smallest_lr
        integrator.lr *= integrator.lr_decrease
        repeated || return integrator
    end
    solver.strength = max(solver.strength, integrator.smallest_strength) * integrator.strength_factor
    return integrator
end

# a step was accepted: the step size grows again, and without sampling noise the regularization is adjusted.
# `energy` is the energy after the step; the solver holds the decomposition at the new parameters.
function adjust!(integrator::AdaptiveEuler, energy)
    solver = integrator.solver
    if solver.sampling_noise && solver.strength > integrator.start_strength && integrator.accepted_since_rejection >= integrator.recovery_wait
        # rejected steps have raised the cut-off or shift, and no step was rejected for a while: one step back down
        solver.strength = max(solver.strength / integrator.strength_factor, integrator.start_strength)
        integrator.lowered_since_rejection = true
        integrator.accepted_since_rejection = 0 # a rejection soon after this counts as a repeated one and undoes it
    end
    if integrator.accepted_in_a_row >= integrator.patience
        removed_per_step = integrator.lr * solver.removed_rate
        if !solver.sampling_noise && solver.regularization == :cutoff && solver.lost_share > integrator.lost_share_limit &&
           removed_per_step > integrator.exact_tolerance * abs(energy) &&
           solver.strength / integrator.strength_factor >= integrator.smallest_strength
            solver.strength /= integrator.strength_factor
            integrator.accepted_in_a_row = 0
        else
            integrator.lr = min(integrator.lr * integrator.lr_increase, integrator.largest_lr)
        end
    end
    if !solver.sampling_noise && solver.regularization == :shift && !isnan(integrator.predicted_change) &&
       abs(integrator.predicted_change) > integrator.exact_tolerance * abs(energy)
        gain = (energy - integrator.accepted_energy) / integrator.predicted_change
        if gain > integrator.gain_good && solver.strength / integrator.strength_factor >= integrator.smallest_strength
            solver.strength /= integrator.strength_factor
        elseif gain < integrator.gain_bad
            solver.strength *= integrator.strength_factor
        end
    end
    return integrator
end

# the number of accepted steps in one window: `window` steps of the start step size, as a span of imaginary time
steps_per_window(integrator::AdaptiveEuler) = round(Int, integrator.window * integrator.start_largest_lr / integrator.largest_lr)

# compare the mean energy of the accepted steps of the last window with the window before (point 3 of the docstring)
function compare_windows!(integrator::AdaptiveEuler)
    steps = steps_per_window(integrator)
    n = length(integrator.energies)
    n - integrator.compared_until >= steps && n - integrator.compared_from >= 2 * steps || return integrator
    integrator.compared_until = n
    recent = n-steps+1:n
    before = n-2*steps+1:n-steps
    fall = mean(integrator.energies[before]) - mean(integrator.energies[recent])

    if !integrator.solver.sampling_noise
        if fall > integrator.exact_tolerance * abs(integrator.energies[end])
            integrator.comparisons_without_fall = 0
        else
            integrator.comparisons_without_fall += 1
        end
    else
        error_of_fall = sqrt(sum(abs2, integrator.energy_errors[before]) + sum(abs2, integrator.energy_errors[recent])) / steps
        if fall > integrator.fall_tolerance * error_of_fall
            integrator.comparisons_without_fall = 0
        else
            integrator.comparisons_without_fall += 1
            integrator.largest_lr = max(integrator.largest_lr * integrator.lr_decrease, integrator.smallest_lr)
            integrator.lr = min(integrator.lr, integrator.largest_lr)
            integrator.compared_from = n # the steps so far were taken with the larger step size
        end
    end
    integrator.converged = integrator.comparisons_without_fall >= integrator.max_halvings
    return integrator
end

# write the step from the accepted parameters into the accepted natural gradient, with the present settings
function prepare_step!(integrator::AdaptiveEuler)
    ng = integrator.accepted_ng
    apply_regularization!(integrator.solver, ng)
    if integrator.converged
        ng.θdot = zero(ng.θdot)
        integrator.predicted_change = 0.0
    else
        θdot = get_θdot(ng; θtype=eltype(integrator.accepted_θ))
        integrator.predicted_change = integrator.lr * real(dot(get_gradient(ng), θdot))
    end
    return integrator
end

# the step to the parameters `θ` with the natural gradient `ng` computed there was accepted
function accept!(integrator::AdaptiveEuler, θ, ng::NaturalGradient)
    solver = integrator.solver
    energy = real(mean(ng.Es))
    solver(ng; compute_error=false) # the decomposition at the new parameters, which adjust! reads
    adjust!(integrator, energy)
    integrator.accepted_θ = θ
    integrator.accepted_ng = ng
    integrator.accepted_energy = energy
    integrator.accepted_energy_error = solver.sampling_noise ? energy_error(ng.Es) : 0.0
    push!(integrator.energies, energy)
    push!(integrator.energy_errors, integrator.accepted_energy_error)
    compare_windows!(integrator)
    return prepare_step!(integrator)
end

# the step from the accepted parameters was rejected; `failed` if the energies could not be computed after it
function reject!(integrator::AdaptiveEuler, Oks_and_Eks_, failed::Bool; kwargs...)
    solver = integrator.solver
    integrator.rejected += 1
    integrator.accepted_in_a_row = 0
    make_more_careful!(integrator)
    if solver.sampling_noise || failed
        # New samples at the accepted parameters (point 1 of the docstring). After a failed step this also puts
        # the objects behind `Oks_and_Eks_` back to the accepted parameters.
        ng = NaturalGradient_timeit_wrapper(integrator.accepted_θ, Oks_and_Eks_; kwargs...)
        integrator.accepted_ng = ng
        integrator.accepted_energy = real(mean(ng.Es))
        integrator.accepted_energy_error = solver.sampling_noise ? energy_error(ng.Es) : 0.0
        integrator.energies[end] = integrator.accepted_energy
        integrator.energy_errors[end] = integrator.accepted_energy_error
    end
    return prepare_step!(integrator)
end

function (integrator::AdaptiveEuler)(θ::AbstractVector{<:Number}, Oks_and_Eks_, mode::String="IMAG"; solver=nothing, kwargs...)
    mode == "IMAG" || throw(ArgumentError("AdaptiveEuler is for imaginary time only: it relies on the energy falling in every step"))

    if integrator.accepted_θ === nothing || θ != integrator.accepted_θ
        # the start of an optimization
        reset_adaptive_euler!(integrator)
        ng_start = NaturalGradient_timeit_wrapper(θ, Oks_and_Eks_; kwargs...)
        isfinite(mean(ng_start.Es)) || throw(ArgumentError("AdaptiveEuler: the energy at the start parameters is not finite, so no step can be compared with it"))
        accept!(integrator, copy(θ), ng_start)
    end
    integrator.converged && return θ, integrator.accepted_ng

    candidate = integrator.accepted_θ .+ integrator.lr .* get_θdot(integrator.accepted_ng; θtype=eltype(θ))
    local ng
    failed = false
    try
        ng = NaturalGradient_timeit_wrapper(candidate, Oks_and_Eks_; kwargs...)
    catch err
        integrator.failures_in_a_row += 1
        (err isa InterruptException || integrator.failures_in_a_row > integrator.patience) && rethrow()
        @warn "AdaptiveEuler: the energies and log-derivatives could not be computed after a step, which is rejected" exception = err
        failed = true
    end

    if failed || energy_rose(integrator, real(mean(ng.Es)), energy_error(ng.Es))
        reject!(integrator, Oks_and_Eks_, failed; kwargs...)
    else
        integrator.failures_in_a_row = 0
        integrator.accepted_in_a_row += 1
        integrator.accepted_since_rejection += 1
        accept!(integrator, candidate, ng)
    end

    integrator.step += 1
    θ .= integrator.accepted_θ
    return θ, integrator.accepted_ng
end
