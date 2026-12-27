function get_resample_probs(Ek_terms, sample; resample_energy=0, normalize=true)
    sample_flipped = Vector{Any}(undef, length(Ek_terms))
    probs = Vector{Float64}(undef, length(Ek_terms))
    for (i, (state, val)) in enumerate(Ek_terms)
        sample_flipped[i] = state
        if state isa Tuple
            sample = () # If state is a Tuple then it tells you which sites to flip. If it is empty, then it means no sites should be fliped, wich is equivalent to the untouched sample.
        end
        if state == sample
            probs[i] = abs2(val - resample_energy)
        else
            probs[i] = abs2(val)
        end
    end
    Z = sum(probs)
    if normalize  
        probs = probs ./ Z
    end
    return probs, sample_flipped, Z
end

# The probabilities of the moves from `sample`, and the moves. Many draws from the same configuration can share them.
function get_moves(sample, ham_op; resample_energy=0, offset=1)
    Ek_terms = QuantumNaturalGradient.get_precomp_sOψ_elems(ham_op, sample; offset)
    Ek_terms[sample] += 0 # gives a diagonal element that is zero an entry
    probs, sample_flipped, Z = get_resample_probs(Ek_terms, sample; resample_energy)
    return iszero(Z) ? ([1.0], [sample]) : (probs, sample_flipped) # Z = 0: H - resample_energy leads nowhere, the sample stays
end

function resample_with_H(sample, ham_op; resample_energy=0, offset=1, moves=get_moves(sample, ham_op; resample_energy, offset))
    probs, sample_flipped = moves
    return sample_flipped[sample_p(probs; normalize=false)]
end

# The terms of the operator that act on at least one of `sites`
function get_terms_at(tso::TensorOperatorSum, sites)
    t, d = (findall(s -> !isdisjoint(s, sites), term_sites) for term_sites in (tso.sites, tso.diag_sites))
    return TensorOperatorSum(tso.tensors[t], tso.diag_tensors[d], tso.diag_dims[d], tso.hilbert, tso.sites[t], tso.diag_sites[d])
end
get_terms_at(tso::Vector{TensorOperatorSum}, sites) = [get_terms_at(tso_i, sites) for tso_i in tso]

"""
get_logprob_resample(
    sample, 
    Ek_terms, 
    logψ_flipped, 
    ham_op; 
    offset=1, 
    resample_energy=0, 
    get_flip_sites=false
)
    sample: The current sample
    Ek_terms: The precomputed terms for the energy
    logψ_flipped: The log of the wavefunction for the flipped samples
    ham_op: The Hamiltonian operator
    resample_energy: The energy offset <H> for the resampled states
"""
function get_logprob_resample(sample, Ek_terms, logψ_flipped, ham_op; resample_energy=0)
    if resample_energy != 0 || isempty(Ek_terms)
        Ek_terms = merge(Dict{Any,Number}(() => 0), Ek_terms) # gives a diagonal element that is zero an entry
    end
    probs, sample_flipped, Z = get_resample_probs(Ek_terms, sample; resample_energy, normalize=false)
    iszero(Z) && return 2real(logψ_flipped[()]) # the sample stays

    # Z of a flipped sample differs from Z only by the terms of H that act on a flipped site
    element(flip) = get(Ek_terms, flip, 0) - (flip == () ? resample_energy : 0)
    for (i, flip) in enumerate(sample_flipped)
        terms = get_terms_at(ham_op, [LinearIndices(sample)[site...] for (site, _) in flip])
        old = get_precomp_sOψ_elems(terms, sample; get_flip_sites=true)
        new = get_precomp_sOψ_elems(terms, apply_flip_site(sample, flip); get_flip_sites=true)
        probs[i] /= Z + sum(abs2(element(f) - get(old, f, 0) + get(new, f, 0)) - abs2(element(f)) for f in union(keys(old), keys(new)); init=0.0)
    end
    logψs = [logψ_flipped[s] for s in sample_flipped]
    
    # \sum_s | ⟨s′| H |s⟩ ⟨s|ψ⟩ |^2 / Z(s)
    # log(sum(probs .* exp.(2 .* real(logψs))))
    logprob = logsumexp(2 .* real(logψs) .+ log.(probs))
    return logprob
end
