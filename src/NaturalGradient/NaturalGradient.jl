include("EnergySummary.jl")
include("Jacobian.jl")
include("Oks.jl")

mutable struct NaturalGradient{T <: Number}
    samples
    J::Jacobian{T}
    Es::EnergySummary
    logψσs::Vector{Complex{Float64}}
    grad
    θdot
    tdvp_error::Union{Real, Nothing}
    importance_weights::Union{Vector{<:Real}, Nothing}
    saved_properties
    real_and_imaginary::Bool # J, Es and θdot belong to the real problem of `real_problem`
    function NaturalGradient(samples, J::Jacobian{T}, Es::EnergySummary,
         logψσs::Vector{Complex{Float64}}, θdot=nothing,
          tdvp_error::Union{Float64, Nothing}=nothing;
          importance_weights=nothing, grad=nothing, saved_properties=nothing, real_and_imaginary=false) where {T <: Number}

        return new{T}(samples, J, Es, logψσs, grad, θdot, tdvp_error, importance_weights, saved_properties, real_and_imaginary)
    end
end

function convert_to_vector(samples::Matrix{T}) where T <: Integer
    return [Vector{T}(samples[i, :]) for i in 1:size(samples, 1)]
end

Base.length(ng::NaturalGradient) = nr_samples(ng.Es)
Base.show(io::IO, ng::NaturalGradient) = print(io, "NaturalGradient($(ng.Es), tdvp_error=$(ng.tdvp_error))")


function get_θdot(ng::NaturalGradient; θtype=ComplexF64, mode="IMAG")
    if ng.real_and_imaginary # first the real parts of all parameters, then their imaginary parts (see real_problem)
        θtype <: Real && throw(ArgumentError("the wave function depends on complex parameters, but the parameter vector is real"))
        # for these parameters i times the step in imaginary time is not the step in real time
        mode == "REAL" && throw(ArgumentError("real-time evolution is not implemented for parameters that enter with their complex conjugates"))
        n = length(ng.θdot) ÷ 2
        return complex.(ng.θdot[1:n], ng.θdot[n+1:end])
    end
    if eltype(ng.θdot) === θtype
        return ng.θdot
    end
    if eltype(ng.θdot) <: Real
        return real(θtype).(ng.θdot)
    else
        if θtype <: Real
            return θtype.(real.(ng.θdot))
        else
            return ng.θdot
        end
    end
end

function centered(Oks::Vector{Vector{T}}) where T <: Number
    m = mean(Oks)
    return [ok .- m for ok in Oks]
end

function NaturalGradient(θ::ParameterTypes, Oks_and_Eks; sample_nr=100, timer=TimerOutput(), kwargs_Oks_and_Eks=Dict(), kwargs...)
    out = @timeit timer "Oks_and_Eks" Oks_and_Eks(θ, sample_nr; kwargs_Oks_and_Eks...)
    kwargs = Dict{Any, Any}(kwargs...)
    saved_properties = Dict{Symbol, Any}()

    if haskey(out, :Eks)
        Eks = out[:Eks]
    else error("Oks_and_Eks should return Dict with key :Eks") end
    if haskey(out, :Oks)
        Oks = out[:Oks]
    else error("Oks_and_Eks should return Dict with key :Oks") end
    if haskey(out, :logψs)
        logψσs = out[:logψs]
    else error("Oks_and_Eks should return Dict with key :logψs") end
    if haskey(out, :samples)
        samples = out[:samples]
    else error("Oks_and_Eks should return Dict with key :samples") end
    if haskey(out, :weights)
        kwargs[:importance_weights] = out[:weights]
    end
    if haskey(out, :nr_nonholomorphic) # see real_problem
        kwargs[:nr_nonholomorphic] = out[:nr_nonholomorphic]
    end
    if haskey(out, :real_parameters) # see real_problem
        eltype(θ) <: Real || !out[:real_parameters] || throw(ArgumentError(":real_parameters needs a real parameter vector, got $(eltype(θ))"))
        kwargs[:real_parameters] = out[:real_parameters]
    end

    for key in keys(out)
        if !(key in [:Eks, :Oks, :logψs, :samples, :weights, :nr_nonholomorphic, :real_parameters])
            saved_properties[key] = out[key]
        end
    end
    kwargs[:saved_properties] = saved_properties

    if Oks isa Tuple
        @assert length(Oks) == 2 "Oks should be a Tuple with 2 elements, Oks and Oks_mean"
        Oks, kwargs[:Oks_mean] = Oks
    end

    if θ isa AbstractVector && Oks isa AbstractMatrix && size(Oks, 2) != length(θ) + get(out, :nr_nonholomorphic, 0)
        throw(DimensionMismatch(":Oks has $(size(Oks, 2)) columns for $(length(θ)) parameters (complex hoppings need the entry :nr_nonholomorphic, see real_problem)"))
    end

    if Eks isa Tuple
        @assert length(Eks) == 3 "Eks should be a Tuple with 3 elements, Eks, Ek_mean and Ek_var"
        Eks, kwargs[:Eks_mean], kwargs[:Eks_var] = Eks
    end

    NaturalGradient(Oks, Eks, logψσs, samples; timer, kwargs...)
end

function NaturalGradient(Oks, Eks::Vector, logψσs::Vector, samples;
    importance_weights=nothing, Eks_mean=nothing, Eks_var=nothing, Oks_mean=nothing,
    solver=nothing, discard_outliers=0., timer=TimerOutput(), verbose=true, saved_properties=nothing, nr_nonholomorphic=0, real_parameters=false)

    if discard_outliers > 0
        Eks, Oks, logψσs, samples, importance_weights = remove_outliers!(Eks, Oks, logψσs, samples, importance_weights; importance_weights, cut=discard_outliers, verbose)
    end

    if importance_weights !== nothing # after the removal of outliers, so that the mean weight of the kept samples is 1
        importance_weights ./= mean(importance_weights)
    end

    Es = EnergySummary(Eks; importance_weights, mean_=Eks_mean, var_=Eks_var)
    J = @timeit timer "jacobi_mean" Jacobian(Oks; importance_weights, mean_=Oks_mean)

    ng = NaturalGradient(samples, J, Es, logψσs; importance_weights, saved_properties)
    if nr_nonholomorphic > 0
        ng = @timeit timer "real_problem" real_problem(ng, nr_nonholomorphic)
    elseif real_parameters
        ng = @timeit timer "real_problem" real_problem(ng)
    end

    # if solver !== nothing, then it's a function that has been passed to the evolve function earlier (cf. min. working example: `solver = QNG.EigenSolver()`)
    if solver !== nothing
        @timeit timer "solver" solver(ng; timer)
    end

    return ng
end

"""
    real_problem(ng::NaturalGradient)

The natural gradient for real parameters `θ` of a complex wave function. `Oks_and_Eks` asks for it with the entry
`:real_parameters => true` of its result. The log-derivatives `O` are then complex, but a parameter can only change by a real
amount: the step is `dθ = -(Re S)⁻¹ Re F`, not the real part of `-S⁻¹ F`. The problem has two real rows for every sample, as
explained below, and one column for every parameter. Everything else is as for a real wave function.

    real_problem(ng::NaturalGradient, nr_nonholomorphic::Integer)

The natural gradient for complex parameters `θ` of which the last `nr_nonholomorphic` enter the wave function together
with their complex conjugates. An example is a complex hopping `η` of a Hermitian Hamiltonian: it contains `η` and
`conj(η)`. One complex log-derivative does not describe such a parameter, so its real and its imaginary part count as
two real parameters. `Oks_and_Eks` asks for this with the entry `:nr_nonholomorphic` of its result. The columns of its
`:Oks` are then

    (∂/∂θ of the other parameters, ∂/∂Re θ of the last ones, ∂/∂Im θ of the last ones).

A real parameter can only change by a real amount. The best real step for `O dθ = -(E_loc - E)` (least squares) is
`dθ = -(Re S)⁻¹ Re F` with the metric `S = <O† O>_c` and the force `F = <O† E_loc>_c`. `Re S` and `Re F` are the metric
and the force of a real problem in which the real and the imaginary part of every sample are two rows. This function
returns that problem, so every solver can solve it. Its parameters are the real parts of all `θ`, then their imaginary
parts; a parameter with the log-derivative `O` has `O` and `i O` for them. [`get_θdot`](@ref) gives the complex step.

The rows carry a factor `√2`, which makes up for their doubled number: metric, force and variance have their true values.
With fewer samples than parameters the solvers use `O O†`, which is not divided by the number of rows: an absolute shift
or cut-off counts there relative to `2N`, not to the number of samples `N`. `uncentered` and the modes `:importance` and
`:no_importance` of `centered` expect one entry per sample, so they are not defined for the energies of this problem.
"""
function real_problem(ng::NaturalGradient, nr_nonholomorphic::Integer)
    O = centered(ng.J)
    N = nr_samples(ng.J)
    n = nr_parameters(ng.J) - nr_nonholomorphic # number of complex parameters
    rows = Matrix{Float64}(undef, 2N, 2n)
    for k in 1:n
        O_re = O[:, k]
        O_im = k <= n - nr_nonholomorphic ? im .* O_re : O[:, k+nr_nonholomorphic]
        rows[:, k] = to_rows(O_re)
        rows[:, n+k] = to_rows(O_im)
    end

    return with_real_rows(ng, rows; real_and_imaginary=true)
end
real_problem(ng::NaturalGradient) = with_real_rows(ng, to_rows(centered(ng.J)); real_and_imaginary=false)

to_rows(x) = sqrt(2) .* vcat(real(x), imag(x)) # the real parts of all samples, then their imaginary parts

# the natural gradient of `ng` with the log-derivatives `rows`, two rows per sample
function with_real_rows(ng::NaturalGradient, rows::Matrix{Float64}; real_and_imaginary::Bool)
    # the rows already contain the weights; the statistics are those of the samples
    Es = EnergySummary(to_rows(centered(ng.Es)), Float64(real(ng.Es.mean)), ng.Es.std_of_mean, ng.Es.var, ng.Es.std_of_var,
                       ng.Es.importance_weights; saved_properties=ng.Es.saved_properties, nr_samples=nr_samples(ng.J))
    return NaturalGradient(ng.samples, Jacobian(rows, zeros(size(rows, 2))), Es, ng.logψσs; importance_weights=ng.importance_weights,
                           saved_properties=ng.saved_properties, real_and_imaginary)
end

function get_gradient(ng::NaturalGradient)
    if ng.grad === nothing
        ng.grad = centered(ng.J)' * centered(ng.Es) .* (2/ length(ng.Es))
    end
    return ng.grad
end


function tdvp_error(ng::NaturalGradient)
    return tdvp_error(ng.J, ng.Es, get_gradient(ng)./2, ng.θdot)
end

function tdvp_error!(ng::NaturalGradient)
    ng.tdvp_error = real(tdvp_error(ng))
    return ng.tdvp_error
end


function tdvp_error(ng::NaturalGradient, ng_control::NaturalGradient)
    return tdvp_error(ng_control.J, ng_control.Es, get_gradient(ng_control)./2, ng.θdot)
end

function tdvp_error!(ng::NaturalGradient, ng_control::NaturalGradient)
    ng.tdvp_error = tdvp_error(ng, ng_control)
    return ng.tdvp_error
end

function tdvp_error(J::Jacobian, Es::EnergySummary, grad_half::Vector, θdot::Vector)
    var_E = var(Es)

    Eks_eff = centered(Es) 
    N = weight_effective_sample_nr(Es) # as in var_E; without weights the number of samples
    var_eff_1 = -Eks_eff' * Eks_eff / (length(Es) - length(Es) / N) # one row per sample, or two (see real_problem)

    f = N / (N - 1)
    var_eff_2 = θdot' * grad_half * f
    
    var_eff = var_eff_1 + real(var_eff_2)

    return 1 + var_eff/var_E/2
end

function tdvp_relative_error(ng::NaturalGradient)
    return tdvp_relative_error(ng.J, ng.Es, ng.θdot)
end

function tdvp_relative_error(ng::NaturalGradient, sr_control::NaturalGradient)
    return tdvp_relative_error(sr_control.J, sr_control.Es, ng.θdot)
end

function tdvp_relative_error(J::Jacobian, Es::EnergySummary, θdot::Vector)
    Eks_eff = -(centered(J) * θdot)
    Eks = centered(Es)
    relative_error = std(Eks_eff .- Eks) / (std(Eks) + 1e-10)
    return relative_error
end

function NaturalGradient_timeit_wrapper(θ, Oks_and_Eks_; kwargs...)
    if haskey(kwargs, :timer) && kwargs[:timer] !== nothing
        ng = @timeit kwargs[:timer] "NaturalGradient" NaturalGradient(θ, Oks_and_Eks_; kwargs...)
    else
        ng = NaturalGradient(θ, Oks_and_Eks_; kwargs...)
    end
    return ng
end

function get_gradient_timeit_wrapper(ng::NaturalGradient; kwargs...)
    if haskey(kwargs, :timer) && kwargs[:timer] !== nothing
        grad = @timeit kwargs[:timer] "get_gradient" get_gradient(ng)
    else
        grad = get_gradient(ng)
    end
    return grad
end

include("outlier.jl")
