abstract type AbstractTensorOperatorSum end

struct TensorOperatorSum <: AbstractTensorOperatorSum
    tensors::Vector{ITensor}
    diag_tensors::Vector{Vector}
    diag_dims::Vector{Vector}
    hilbert::Array{<:Index}
    sites::Vector{Vector}
    diag_sites::Vector{Vector}
end
Base.size(t::TensorOperatorSum, args...) = size(t.hilbert, args...)
Base.ndims(t::TensorOperatorSum) = ndims(t.hilbert)

Base.show(io::IO, t::TensorOperatorSum) = print(io, "TensorOperatorSum(nr_tensors=$(length(t.tensors)), hilbert_size=$(size(t)))")


function insert_JW_string(o::ITensors.Scaled, hilbert::Array)
    c = ITensors.coefficient(o)
    p = ITensors.argument(o)  # Prod{Op}
    q, string = insert_JW_string(p, hilbert)
    return c * q, string
end

"""
    insert_JW_string(p::ITensors.Prod{ITensors.Op}, hilbert)

    Inserts the Jordan-Wigner strings if the sitetype is fermionic. The operators keep their order, and the fermionic ones are
    taken in pairs: a, b on the sites x, y become a F_m ... F_n b with m = min(x, y) and n = max(x, y) - 1. The strings of a
    and b on the sites before m cancel. N = Cdag C has no string.
    The F on sites without an operator of `p` are not inserted, but returned as a list of these sites.
"""
function insert_JW_string(p::ITensors.Prod{ITensors.Op}, hilbert::Array)
    q, string = ITensors.Prod{ITensors.Op}(), Int[]
    p_sites = [only(ITensors.sites(op)) for op in p]
    x = nothing # site of the fermionic operator that still waits for its partner
    for op in p
        y = only(ITensors.sites(op))
        if ITensors.has_fermion_string(ITensors.which_op(op), hilbert[y])
            if isnothing(x)
                x = y
            else
                for n in min(x, y):max(x, y)-1
                    n in p_sites ? (q *= ITensors.Op("F", n)) : symdiff!(string, n) # F^2 = 1
                end
                x = nothing
            end
        end
        q *= op
    end
    isnothing(x) || throw(ArgumentError("a term of the Hamiltonian has an odd number of fermionic operators: $p"))
    return q, string
end

"""
    TensorOperatorSum(tensors, hilbert, sites)
    Generates a TensorOperatorSum from a hamiltonian and a hilbert space. It precomputes the sites where the operator acts on.
    The sites of every tensor are in increasing order. Keep to it if you add a tensor by hand: `resample=true` relies on it.
"""
function TensorOperatorSum(ham::OpSum, hilbert::Array; combine_tensors=true, sort_diag=true)

    tensors = Vector{ITensor}()
    sites = Vector{Vector{Int}}()
    diag_tensors = Vector{Vector}()
    diag_dims = Vector{Vector}()
    diag_sites = Vector{Vector{Int}}()

    hilbert_flat = hilbert
    if ndims(hilbert) > 1
        hilbert_flat = hilbert[:]
        ## Reduce dimensionality of hamiltonian to 1D for compatibility pourposes
        ham = reduce_dim(ham, size(hilbert))
    end
    
    for (i, o) in enumerate(ham)
        o, string = insert_JW_string(o, hilbert_flat) # changes only terms with fermionic operators, for every site type (Fermion, Electron, tJ, ...)

        t = ITensor(o, hilbert[:])
        if !is_diagonal(t) || !sort_diag
            push!(tensors, t)
            push!(sites, [get_active_sites(o); string]) # the tensor acts on the first sites, the string only gives a sign
        else
            as = unique(get_active_sites(o))
            v = get_diagonal_representation(t, hilbert_flat[as])
            push!(diag_tensors, v)
            push!(diag_dims, dims(hilbert_flat[as]))
            push!(diag_sites, as)
        end
    end

    tso = TensorOperatorSum(tensors, diag_tensors, diag_dims, hilbert, sites, diag_sites)
    if combine_tensors
        tso = combine_tensors_at_same_site(tso)
    end

    cast_real_if_complex_is_zero!(tso)
    return tso
end

convert_eltype(::Type{S}, t::ITensor) where S = ITensor(S.(t.tensor))
TensorOperatorSum(::Type{S}, t::TensorOperatorSum) where S = TensorOperatorSum(convert_eltype.(S, t.tensors), t.hilbert, t.sites)

function is_diagonal(Oper::ITensor)
    pair = []
    indis = inds(Oper)
    for i in 1:length(indis)-1
        for j in i+1:length(indis)
            if noprime(indis[i]) == noprime(indis[j])
                push!(pair, (i,j))
            end
        end
    end

    len = Int(sqrt(prod(dim.(indis))))
    v = zeros(len)

    nonTrivialOperations = findall(x -> x != 0, Oper.tensor)
    for ci in nonTrivialOperations
        for p in pair
            if ci[p[1]] != ci[p[2]]
                return false
            end
        end
    end
    return true
end

function get_diagonal_representation(Oper::ITensor, active_site_inds)
    Oper = permute(Oper, reduce(vcat, [[active_site_inds[i]', active_site_inds[i]] for i in 1:length(active_site_inds)]))

    len = Int(prod(dims(active_site_inds)))
    v = zeros(len)
    nonTrivialOperations = findall(x -> x != 0, Oper.tensor)
    for ci in nonTrivialOperations
        S = 0
        for i in 1:length(active_site_inds)
            S += prod(dims(active_site_inds)[1:i-1]) * (ci[2*i]-1)
        end
        v[S + 1] = Oper[ci][1]
    end
    return v
end


function get_precomp_sOψ_elems_slow!(tensor::ITensor, sites::Vector, sample_, hilbert; sum_precompute=DefaultOrderedDict(()->0), offset=1, get_flip_sites=false)
    sample_r = sample_[sites]
    hilbert_r = hilbert[sites]
    
    indices_sample = collect(hi' => s for (hi, s) in zip(hilbert_r, sample_r)) # Selects the indices that act on the tensor from the left O|s>
    
    for sample_r2 in bitstring_permutations(length(sites))
        sample_r2 .+= offset
        indices = vcat(indices_sample, collect(hi => s for (hi, s) in zip(hilbert_r, sample_r2))) # <s'|
        vi = tensor[indices...] # <s'|O|s>
        if vi != 0.
            key = find_flip_site(sample_r .- offset, sample_r2 .- offset, sites)
            sum_precompute[key] += vi
        end
    end

    return sum_precompute
end

"""
Generates a Dictionary with the entries being (sample_config => energy_weight) so that Ek=sum energy_weight * exp(logψ(sample_config) - logψ(sample))
get_precomp_sOψ_elems(
    tensor::ITensor, 
    sites::Vector, 
    sample_, 
    hilbert; 
    sum_precompute = DefaultOrderedDict(()->0), 
    offset=1, 
    get_flip_sites=false # If true, it will give a Dictionary Dict(sites_flipped=>energy_weight) instead of Dict(s'=>energy_weight)
    sites_fliiped: First index is the site, second the new s'_i.
)
"""
function get_precomp_sOψ_elems!(tensor::ITensor, sites::Vector, sample_, hilbert; sum_precompute=DefaultOrderedDict(()->0), offset=1)
    
    n = ndims(tensor) ÷ 2
    sign = iseven(count(in((2, 3)), sample_[sites[n+1:end]])) ? 1 : -1 # F is -1 for the states 2 and 3 of Fermion, Electron and tJ
    sites = sites[1:n]
    sample_r = sample_[sites]
    
    for (sample_r2, vi) in nonzero_row(array(tensor), inds(tensor), hilbert[sites], sample_r)
        key = find_flip_site(sample_r .- offset, sample_r2 .- offset, sites)
        # Key is in the format ((site_flipped, s'_i), ...)
        sum_precompute[key] += sign * vi
    end
    
    return sum_precompute
end

# The nonzero elements of the row <s|O of an operator O, as tuples (s', <s|O|s'>). `elements` are the elements of O, its
# dimensions belong to the indices `indices`. They are read one by one, because this runs for every term of every sample.
function nonzero_row(elements::Array{T,N}, indices, hilbert_r, s) where {T,N}
    length(hilbert_r) == N ÷ 2 || throw(DimensionMismatch("an operator with $N indices does not act on $(length(hilbert_r)) sites"))
    step(index) = stride(elements, findfirst(==(index), indices)) # from one value of the index to the next one in the memory
    start = 1 + sum(step.(prime.(hilbert_r)) .* (s .- 1))
    steps = ntuple(k -> step(hilbert_r[k]), Val(N ÷ 2))
    row = Tuple{NTuple{N ÷ 2,Int},T}[]
    for s2 in CartesianIndices(ntuple(k -> dim(hilbert_r[k]), Val(N ÷ 2)))
        element = elements[start + sum(steps .* (Tuple(s2) .- 1))]
        element != 0 && push!(row, (Tuple(s2), element))
    end
    return row
end

"""
find_flip_site([1, 2], [2,2], [4, 5])

1-element Vector{Any}:
 (4, 2)
"""
function find_flip_site(sample_orig, sample_shifted, sites)
    diffs = []
    for (i, s_orig, s_shift) in zip(sites, sample_orig, sample_shifted)
        if s_orig != s_shift
            push!(diffs, (i, s_shift))
        end
    end
    return (diffs...,)
end

function apply_flip_site(sample, patch)
    sample_c = copy(sample)
    for (index, value) in patch
        sample_c[index...] = value
    end
    return sample_c
end

function get_precomp_sOψ_elems(tso::Vector{TensorOperatorSum}, sample_::Array; sum_precompute = DefaultOrderedDict(()->0), offset=1, get_flip_sites=false)
    for tso_i in tso
        sum_precompute = get_precomp_sOψ_elems(tso_i, sample_; sum_precompute, offset, get_flip_sites)
    end
    return sum_precompute
end


function get_precomp_sOψ_elems(tso::TensorOperatorSum, sample_::Array{T, N}; sum_precompute=DefaultOrderedDict(()->0), offset=1, get_flip_sites=false, kwargs...) where {T <: Int, N}
    @assert size(sample_) == size(tso)
    sample_ = sample_[:] # Flatten the sample
    sample_o = sample_ .+ offset # Shift the sample from 0...N-1 to 1...N
    @assert all(sample_o .> 0) "Sample must be composed of positive integers instead of $sample_"
    
    hilbert = vec(tso.hilbert)
    for (tensor, sites) in zip(tso.tensors, tso.sites)
        get_precomp_sOψ_elems!(tensor, sites, sample_o, hilbert; sum_precompute, offset, kwargs...)
    end

    for (tensor, dimen, sites) in zip(tso.diag_tensors, tso.diag_dims, tso.diag_sites)
        S, step = 0, 1
        for (site, d) in zip(sites, dimen)
            S += step * (sample_o[site]-1)
            step *= d
        end
        sum_precompute[()] += tensor[S+1]
    end

    # Remove zeros and make real if the imaginary part is too small
    for (key, value) in sum_precompute
        if value == 0.
            delete!(sum_precompute, key)
        elseif value isa Complex && abs(imag(value))/(abs(real(value))+1e-10) < 1e-14
            sum_precompute[key] = real(value)
        end
    end

    # If get_flip_sites is false it will compute the samples with the flipped sites applied to it
    if !get_flip_sites
        for (diff, v) in copy(sum_precompute) # Copy to avoid changing the dictionary while iterating
            if diff isa Tuple
                sample_flipped = apply_flip_site(sample_, diff)
                sum_precompute[sample_flipped] += v
                delete!(sum_precompute, diff)
            end
        end
    end
    
    # If not 1D, reshape the samples
    if ndims(tso) > 1
        increase_dim!(sum_precompute, size(tso))
    end
    return sum_precompute
end

function inner_div_ψ(sample_, tso::TensorOperatorSum, logψ_func; logψ_sample=nothing)
    sum_precompute = get_precomp_sOψ_elems(tso, sample_)
    
    if logψ_sample === nothing
        logψ_sample = logψ_func(sample_)
    end
    
    O0 = 0
    if sample_ in keys(sum_precompute)
        O0 = sum_precompute[sample_]
        delete!(sum_precompute, sample_)
    end
    
    O = sum(weight * exp(logψ_func(sample_r) - logψ_sample) for (sample_r, weight) in sum_precompute; init=O0)
    if O isa Complex && abs(imag(O))/(abs(real(O))+1e-10) < 1e-14
        O = real(O)
    end
    return O
end

get_Ek(sample_, tso::TensorOperatorSum, logψ_func; logψ_sample=nothing) = inner_div_ψ(sample_, tso, logψ_func; logψ_sample)

inner_div_ψ(sample_, opsum::OpSum, logψ_func, hilbert; logψ_sample=nothing) = inner_div_ψ(sample_, TensorOperatorSum(opsum, hilbert), logψ_func; logψ_sample)
get_Ek(sample_, opsum::OpSum, logψ_func, hilbert; logψ_sample=nothing) = inner_div_ψ(sample_, opsum, logψ_func, hilbert; logψ_sample)

# TODO write a more general version for higher physical dimensions
function bitstring_permutations(n)
    ss = []
    for i = 0:2^n-1
       s = bitstring(i)
       s = s[end-n+1:end]
       s = [parse(Int, si) for si in s]
       push!(ss, s)
    end
    return ss
end

# The sites of a term, each once and in increasing order, in whatever order the term names them. So all terms with the same
# sites are combined into one tensor, and a spin flip has the same key in every term.
function get_active_sites(o::Scaled)
    return sort(unique(a.sites[1] for a in ITensors.argument(o).args[1]))
end

## Reduce dimensionality of hamiltonian to 1D for compatibility pourposes
reduce_dim(O::Op, size::Tuple) = ITensors.Op(O.which_op, reduce_dim(O.sites[1], size))
reduce_dim(v::Vector, size::Tuple) = [reduce_dim(vi, size) for vi in v]
function reduce_dim(t::Tuple, size::Tuple)
    n = 0
    mul = 1
    for (ti, si) in zip(t, size)
        n += mul * (ti-1)
        mul *= si
    end
    return n + 1
end
function increase_dim(t::Integer, size::Tuple)
    n = t - 1
    t = []
    for si in size
        push!(t, n % si + 1)
        n ÷= si
    end
    return tuple(t...)
end

function increase_dim(ts::Tuple, size::Tuple)
    if length(ts) == length(size)
        return ts
    elseif length(ts) == 1
        return increase_dim(ts[1], size)
    else
        error("Not Implemented")
    end
end

function increase_dim(sample_::AbstractArray, size_)
    sample_high = reshape(sample_, size_)
    @assert size(sample_high) != size(sample_) "The size of the sample should be different from the original size"
    return sample_high
end


function increase_dim(sum_precompute::DefaultOrderedDict, size_)
    sum_precompute2 = DefaultOrderedDict(()->0)
    for (obj, v) in sum_precompute
        if obj isa Tuple # If it is a tuple, it means that it stores the difference between the original S and the flipped S'
            diff = obj
            diff_res = []
            for (i, s) in diff
                push!(diff_res, (increase_dim(i, size_), s))
            end
            diff_res = Tuple(diff_res)
            sum_precompute2[diff_res] += v
        
        elseif obj isa AbstractArray # If it is not a tuple, it means that it should stores S'
            sample__ = obj
            sum_precompute2[reshape(sample__, size_)] += v
        
        else
            error("sum_precompute should be composed of Tuples or AbstractArrays")
        end
    end
    return sum_precompute2
end

function increase_dim!(sum_precompute::DefaultOrderedDict, size_)
    for (obj, v) in copy(sum_precompute)
        if obj isa Tuple # If it is a tuple, it means that it stores the difference between the original S and the flipped S'
            diff = obj
            diff_high = []
            for (i, s) in diff
                push!(diff_high, (increase_dim(i, size_), s))
            end
            diff_high = Tuple(diff_high)
            if diff_high != diff
                sum_precompute[diff_high] += v
                delete!(sum_precompute, obj)
            end
        
        elseif obj isa AbstractArray # If it is not a tuple, it means that it should stores S'
            sample__ = obj
            sample_high = reshape(sample__, size_)
            @assert size(sample_high) != size(sample__) "The size of the sample should be different from the original size"
            sum_precompute[sample_high] += v
            delete!(sum_precompute, sample__)
        
        else
            error("sum_precompute should be composed of Tuples or AbstractArrays")
        end
    end
    return sum_precompute
end


function reduce_dim!(O::ITensors.Scaled, size::Tuple)
    a = ITensors.argument(O)
    a.args[1] .= reduce_dim(a.args[1], size)
end

function reduce_dim(O::ITensors.OpSum, size::Tuple)
    O_c = deepcopy(O)
    for oi in O_c
        reduce_dim!(oi, size)
    end
    return O_c
end

second(x) = x[2]
function combine_tensors_at_same_site(tso::TensorOperatorSum)
    d = Dict()
    for (sites, tensor) in zip(tso.sites, tso.tensors)
        if sites in keys(d)
            d[sites] .+= tensor 
        else
            d[sites] = tensor         
        end
    end
    tensors_sites = collect(d)
    sites = first.(tensors_sites)
    tensors = second.(tensors_sites)

    return TensorOperatorSum(tensors, tso.diag_tensors, tso.diag_dims, tso.hilbert, sites, tso.diag_sites)
end

function cast_real_if_complex_is_zero!(tso::TensorOperatorSum)
    for (i, t) in enumerate(tso.tensors)
        if eltype(t) <: Complex && norm(imag(t)) < 1e-14
            tso.tensors[i] = real(t)
        end
    end
end