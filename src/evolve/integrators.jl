# -----------------------------------
# Abstract types and common utilities
# -----------------------------------

abstract type AbstractIntegrator end
abstract type AbstractCompositeIntegrator <: AbstractIntegrator end
abstract type AbstractSchedule end

function Base.getproperty(integrator::AbstractCompositeIntegrator, property::Symbol)
    if property === :lr || property === :step
        return getproperty(integrator.integrator, property)
    else
        return getfield(integrator, property)
    end
end

function clamp_and_norm!(gradients, clip_val, clip_norm)
    clamp!(gradients, -clip_val, clip_val)
    norm(gradients) > clip_norm ? gradients .= (gradients ./ norm(gradients)) .* clip_norm : nothing
    return gradients
end

# -----------------------------------
# Euler Integrator
# -----------------------------------

# Euler integrator structure
mutable struct Euler <: AbstractIntegrator
    lr::Float64
    step::Integer
    use_clipping::Bool
    clip_norm::Float64
    clip_val::Float64
    Euler(;lr=0.05, step=0, use_clipping=false, clip_norm=10.0, clip_val=1.0) = new(lr, step, use_clipping, clip_norm, clip_val)
end

# Euler integrator step function
function (integrator::Euler)(θ::ParameterTypes, Oks_and_Eks_, mode::String="IMAG"; kwargs...)
    
    θtype = eltype(θ)
    h = integrator.lr
    if mode=="REAL" h *= im end

    ng = NaturalGradient_timeit_wrapper(θ, Oks_and_Eks_; kwargs...)
    g = get_θdot(ng; θtype, mode)
    if integrator.use_clipping clamp_and_norm!(g, integrator.clip_val, integrator.clip_norm) end

    θ .+= h .* g
    integrator.step += 1

    return θ, ng
end

# -----------------------------------
# Classic Runge Kutta 4 integrator
# -----------------------------------

# (classic) RK4 integrator structure
mutable struct RK4 <: AbstractIntegrator
    lr::Float64
    step::Integer
    use_clipping::Bool
    clip_norm::Float64
    clip_val::Float64

    RK4(;lr=0.05, step=0, use_clipping=false, clip_norm=5.0, clip_val=1.0) = new(lr, step, use_clipping, clip_norm, clip_val)
end

# (classic) RK4 integrator step function
function (integrator::RK4)(θ::ParameterTypes, Oks_and_Eks_::Function, mode::String="IMAG"; kwargs...)

    θtype = eltype(θ)
    h = integrator.lr
    if mode=="REAL" h *= im end

    ng1 = NaturalGradient_timeit_wrapper(θ, Oks_and_Eks_; kwargs...)
    k1 = get_θdot(ng1; θtype, mode)
    if integrator.use_clipping clamp_and_norm!(k1, integrator.clip_val, integrator.clip_norm) end

    θ2 = deepcopy(θ)  
    θ2 .+= (h/2) .* k1
    ng2 = NaturalGradient_timeit_wrapper(θ2, Oks_and_Eks_; kwargs...)
    k2 = get_θdot(ng2; θtype, mode)
    if integrator.use_clipping clamp_and_norm!(k2, integrator.clip_val, integrator.clip_norm) end
    
    θ3 = deepcopy(θ)  
    θ3 .+= (h/2) .* k2
    ng3 = NaturalGradient_timeit_wrapper(θ3, Oks_and_Eks_; kwargs...)
    k3 = get_θdot(ng3; θtype, mode)
    if integrator.use_clipping clamp_and_norm!(k3, integrator.clip_val, integrator.clip_norm) end

    θ4 = deepcopy(θ)  
    θ4 .+= h .* k3
    ng4 = NaturalGradient_timeit_wrapper(θ4, Oks_and_Eks_; kwargs...)
    k4 = get_θdot(ng4; θtype, mode)
    if integrator.use_clipping clamp_and_norm!(k4, integrator.clip_val, integrator.clip_norm) end

    # GC.gc()
    @. θ += (h/6) * (k1 + 2*k2 + 2*k3 + k4)

    integrator.step += 1

    return θ, ng1
end

# -----------------------------------------------------------
# Generic Runge Kutty integrator 
# -----------------------------------------------------------

# generic Runge Kutta integrator step function (compatible with any of the following RK type structs)
function generic_RK_step(integrator::AbstractIntegrator, θ::ParameterTypes, Oks_and_Eks_::Function, mode::String="IMAG"; kwargs...)

    let integratortype = typeof(integrator)
        if !(hasfield(integratortype, :A) && hasfield(integratortype, :B) && hasfield(integratortype, :C))
            throw(ArgumentError("The function generic_RK_step has to be provided with a Runge Kutta type integrator that has fields A, B and C corresponding to Butchers tableau"))
        end
    end

    # load parameters corresponding to Butchers tableau. The cs are not actually used here, as dθ/dt is not explicitly time dependent.
    A, bs, cs = integrator.A, integrator.B, integrator.C
    
    # load learning rate, enforce real time evolution if necessary, determine eltype of the parameter vector
    θtype = eltype(θ)
    h = integrator.lr
    if mode=="REAL" h *= im end

    # needed both for intermediary evaluations and final update
    ks = Vector{Vector{θtype}}(undef, length(bs)) # note that although typeof(θ) <: QuantumNaturalGradient.Parameters,  get_θdot returns a Vector{eltype(θ)}, and that is what will be stored in ks.
    # first natural gradient (i.e. of the current state before updating) will be saved and later returned alongside the updated θ 
    # (complex parameters can have a real problem, see real_problem)
    ng1 = Vector{NaturalGradient{<:Union{θtype,Real}}}(undef, 1)

    for i in eachindex(bs)
        θ_ = deepcopy(θ)
        for j in 1:i-1
            @. θ_ += h * A[i,j] * ks[j]
        end
        ng = NaturalGradient_timeit_wrapper(θ_, Oks_and_Eks_; kwargs...)
        ks[i] = get_θdot(ng; θtype, mode)
        if integrator.use_clipping clamp_and_norm!(ks[i], integrator.clip_val, integrator.clip_norm) end
        # keep 1st natural gradient to return later
        if i == 1
            ng1[] = ng
        end
    end

    for (b,k) in zip(bs, ks)
        @. θ += h * b * k
    end

    integrator.step += 1

    return θ, ng1[]
end

#= Generic RK (Runge Kutta) integrator structure
    Can be passed custom butchers tableaus (of any dimensionality).
    With default A, B and C it should be functionally identical to the `RK4` struct, but it was observed that computations are not identital (maybe the compiler does not optimize away all multiplications with 0?).
=#
mutable struct RK <: AbstractIntegrator
    lr::Float64
    step::Integer
    use_clipping::Bool
    clip_norm::Float64
    clip_val::Float64
    # values from Butchers tableau:
    A::Matrix{Float64}
    B::Vector{Float64}
    C::Vector{Float64}

    RK(;lr=0.05, step=0, use_clipping=false, clip_norm=5.0, clip_val=1.0,
        A::Matrix{Float64}=[ # A coefficients of Butchers tableau. Default values correspond to classic RK4
              0    0  0  0;
            1/2    0  0  0;
              0  1/2  0  0;
              0    0  1  0
        ],
        B::Vector{Float64}=[ # b coefficients of Butchers tableau. Default values correspond to classic RK4
            1/6,
            1/3,
            1/3,
            1/6
        ],
        C::Vector{Float64}=[ # c coefficients of Butchers tableau. Default values correspond to classic RK4
              0,
            1/2,
            1/2,
              1
        ]  
    ) = if size(A)[1]==size(A)[2]==length(B)==length(C)
        new(lr, step, use_clipping, clip_norm, clip_val, A, B, C)
    else
        throw(ArgumentError("Dimensionality of Butchers Tableau coefficients (A::Matrix, B::Vector and C::Vector) does not match."))
    end
end

# generic RK integrator step function
function (integrator::RK)(θ::ParameterTypes, Oks_and_Eks_::Function, mode::String="IMAG"; kwargs...)
    return generic_RK_step(integrator, θ, Oks_and_Eks_, mode; kwargs...)
end

# --------------------------------------------------------------
# More Runge Kutta type integrators with fixed Butchers tableaus
# --------------------------------------------------------------

#= 3/8ths rule integrator structure
    In this 4th order scheme, almost all error constants are smaller compared to the classic RK4 (with the drawback of needing more floating point operations).
=#
mutable struct RK4_3_8ths <: AbstractIntegrator
    lr::Float64
    step::Integer
    use_clipping::Bool
    clip_norm::Float64
    clip_val::Float64
    # values from Butchers tableau:
    A::Matrix{Float64}
    B::Vector{Float64}
    C::Vector{Float64}

    RK4_3_8ths(;lr=0.05, step=0, use_clipping=false, clip_norm=5.0, clip_val=1.0) = new(
        lr, step, use_clipping, clip_norm, clip_val,
        [ # A coefficients of Butchers tableau
               0   0  0  0;
             1/3   0  0  0;
            -1/3   1  0  0;
               1  -1  1  0
        ],
        [ # b coefficients of Butchers tableau
            1/8,
            3/8,
            3/8,
            1/8
        ],
        [ # c coefficients of Butchers tableau
              0,
            1/3,
            2/3,
              1
        ] 
    )
end

# 3/8ths rule integrator step function
function (integrator::RK4_3_8ths)(θ::ParameterTypes, Oks_and_Eks_::Function, mode::String="IMAG"; kwargs...)
    return generic_RK_step(integrator, θ, Oks_and_Eks_, mode; kwargs...)
end

#= Ralstons RK4 scheme integrator structure
    This RK4 scheme minimizes the local truncation error for a certain type of problem.
=#
mutable struct RK4_Ralston <: AbstractIntegrator
    lr::Float64
    step::Integer
    use_clipping::Bool
    clip_norm::Float64
    clip_val::Float64
    # values from Butchers tableau:
    A::Matrix{Float64}
    B::Vector{Float64}
    C::Vector{Float64}

    RK4_Ralston(;lr=0.05, step=0, use_clipping=false, clip_norm=5.0, clip_val=1.0) = new(
        lr, step, use_clipping, clip_norm, clip_val,
        [ # A coefficients of Butchers tableau
                                       0                            0                                  0  0;
                                     2/5                            0                                  0  0;
            (-2_889+1_428*sqrt(5))/1_024  (3_785-1_620*sqrt(5))/1_024                                  0  0;
            (-3_365+2_094*sqrt(5))/6_040   (-975-3_046*sqrt(5))/2_552  (467_040+203_968*sqrt(5))/240_845  0
        ],
        [ # b coefficients of Butchers tableau
                             (263 + 24*sqrt(5)) / 1_812,
                          (125 - 1_000*sqrt(5)) / 3_828,
            (3_426_304 + 1_661_952*sqrt(5)) / 5_924_787,
                                 (30 - 4*sqrt(5)) / 123
        ],
        [ # c coefficients of Butchers tableau
                        0,
                      2/5,
            -3*sqrt(5)/16,
                        1
        ]
    )
end

# Ralstons RK4 integrator step function
function (integrator::RK4_Ralston)(θ::ParameterTypes, Oks_and_Eks_::Function, mode::String="IMAG"; kwargs...)
    return generic_RK_step(integrator, θ, Oks_and_Eks_, mode; kwargs...)
end

#=  RK45 (DOPRI5) integrator structure
 This scheme uses 7 evaluations per step (practically 6, because of FSAL) to get a 5th-order global error.
 Because the 4th order accurate solution can be computed with no additional evaluations, it would also be possible to calculate the error of the 4th order solution in every step and implement an adaptive stepsize based on that (give RK45 struct additional fields B_4th_order, current_error and error_tol, then in every loop calculate and update current_error and "if current_error > error_tol : decrease integrator.step (and optionally repeat the current step) : augment integrator.step (or don't change anything)").
=#
 mutable struct RK45 <: AbstractIntegrator
    lr::Float64
    step::Integer
    use_clipping::Bool
    clip_norm::Float64
    clip_val::Float64
    # values from Butchers tableau:
    A::Matrix{Float64}
    B::Vector{Float64}
    C::Vector{Float64}
    # FSAL ("first same as last") variables (stored here between integrator step function calls):
    FSAL_k
    FSAL_ng

    RK45(;lr=0.05, step=0, use_clipping=false, clip_norm=5.0, clip_val=1.0) = new(
        lr, step, use_clipping, clip_norm, clip_val,
        [ # A coefficients of Butchers tableau
                       0              0             0         0              0      0  0;
                     1/5              0             0         0              0      0  0;
                    3/40           9/40             0         0              0      0  0;
                   44/45         -56/15          32/9         0              0      0  0;
            19_372/6_561  −25_360/2_187  64_448/6_561  −212/729              0      0  0;
             9_017/3_168        -355/33  46_732/5_247    49/176  -5_103/18_656      0  0;
                  35/384              0     500/1_113   125/192   -2_187/6_784  11/84  0;
        ],
        [ # b coefficients of Butchers tableau
                  35/384,
                       0,
               500/1_113,
                 125/192,
            -2_187/6_784,
                   11/84,
                       0
        ],
        [ # c coefficients of Butchers tableau
               0,
             1/5,
            3/10,
             4/5,
             8/9,
               1,
               1
        ],
        nothing,
        nothing
    )
end

# RK45 integrator step function (has its own step function to include FSAL handling)
function (integrator::RK45)(θ::ParameterTypes, Oks_and_Eks_::Function, mode::String="IMAG"; kwargs...)

    θtype = eltype(θ)
    h = integrator.lr
    if mode=="REAL" h *= im end

    # load parameters corresponding to Butchers tableau. The cs are not actually used here, as dθ/dt is not explicitly time dependent.
    A, bs, cs = integrator.A, integrator.B, integrator.C

    # needed both for intermediary evaluations and final update
    ks = Vector{Vector{θtype}}(undef, length(bs)) # note that although typeof(θ) <: QuantumNaturalGradient.Parameters,  get_θdot returns a Vector{eltype(θ)}, and that is what will be stored in ks.
    # first natural gradient (i.e. of the current state before updating) will be saved and later returned alongside the updated θ 
    # (complex parameters can have a real problem, see real_problem)
    ng1 = Vector{NaturalGradient{<:Union{θtype,Real}}}(undef, 1)

    for i in eachindex(bs)
        θ_ = deepcopy(θ)
        for j in 1:i-1
            @. θ_ += h * A[i,j] * ks[j]
        end
        # first evaluation from this step is identical to to the last evaluation from the previous step (unless there is no previous step).
        if i == 1 && integrator.FSAL_k !== nothing && integrator.FSAL_ng !== nothing # check this instead of integrator.step>1, because when saving the integrator to a callback file, saving it including FSAL_k and FSAL_ng is excessive data usage, i.e. its better to set them to nothing before saving, but then in a restart scenario, step>1 but the fsals would still be nothing.
            ks[1] = integrator.FSAL_k
            ng1[] = integrator.FSAL_ng
        else
            ng = NaturalGradient_timeit_wrapper(θ_, Oks_and_Eks_; kwargs...)
            # keep 1st natural gradient to return later
            if i == 1
                ng1[] = ng
            end
            ks[i] = get_θdot(ng; θtype, mode)
            if integrator.use_clipping clamp_and_norm!(ks[i], integrator.clip_val, integrator.clip_norm) end
        end
        # save last evaluation because it is identical to the first evaluation from the next step.
        if i == length(bs)
            integrator.FSAL_k = ks[i]
            integrator.FSAL_ng = ng
        end
    end

    for (b,k) in zip(bs, ks)
        @. θ += h * b * k
    end

    integrator.step += 1

    return θ, ng1[]
end

# For use within callback functions: function that, if requested, returns a copy of an RK45 integrator without its FSAL arrays (and without changing the preexisting struct or crating any copies of/containing the FSAL arrays)
function (integrator::RK45)(; copy_without_FSAL::Bool=true)
    if copy_without_FSAL && (integrator.FSAL_k !== nothing || integrator.FSAL_ng !== nothing)
        # create new struct where the FSAL fields are nothing (as per default)
        slim_integrator = RK45(lr=integrator.lr, step=integrator.step, use_clipping=integrator.use_clipping, clip_norm=integrator.clip_norm, clip_val=integrator.clip_val)
        return slim_integrator
    else
        return integrator
    end
end