# The moves of the resampling from one configuration, as the changed sites (`()`: it stays), and |⟨S|H - resample_energy|S₀⟩|²
# for each of them. `Ek_terms` has no entry for a diagonal element of H that is zero.
function get_resample_probs(Ek_terms; resample_energy=0)
    flips = union(collect(keys(Ek_terms)), [()])
    probs = Float64[abs2(get(Ek_terms, flip, 0) - (flip == () ? resample_energy : 0)) for flip in flips]
    iszero(sum(probs)) && return [1.0], [()] # H - resample_energy leads nowhere: the configuration stays
    return probs, flips
end

# The probabilities of the moves from `sample` and the moves. Many draws from the same configuration can share them.
function get_moves(sample, ham_op; resample_energy=0, offset=1)
    Ek_terms = get_precomp_sOψ_elems(ham_op, sample; offset, get_flip_sites=true)
    probs, flips = get_resample_probs(Ek_terms; resample_energy)
    return probs ./ sum(probs), flips
end

function resample_with_H(sample, ham_op; resample_energy=0, offset=1, moves=get_moves(sample, ham_op; resample_energy, offset))
    probs, flips = moves
    return apply_flip_site(sample, flips[sample_p(probs; normalize=false)]) # normalizing writes into probs, which threads may share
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
    resample_energy=0
)
    sample: The current sample
    Ek_terms: The precomputed terms for the energy, with the flipped sites as keys
    logψ_flipped: The log of the wavefunction for the flipped samples, and for the sample itself under the key ()
    ham_op: The Hamiltonian operator
    resample_energy: The energy offset <H> for the resampled states
"""
function get_logprob_resample(sample, Ek_terms, logψ_flipped, ham_op; resample_energy=0)
    probs, flips = get_resample_probs(Ek_terms; resample_energy)

    # Z(s) differs from Z(sample) only by the terms of H that act on a changed site
    Z = sum(probs)
    element(flip) = get(Ek_terms, flip, 0) - (flip == () ? resample_energy : 0)
    for (i, flip) in enumerate(flips)
        terms = get_terms_at(ham_op, [LinearIndices(sample)[site...] for (site, _) in flip])
        old = get_precomp_sOψ_elems(terms, sample; get_flip_sites=true)
        new = get_precomp_sOψ_elems(terms, apply_flip_site(sample, flip); get_flip_sites=true)
        probs[i] /= Z + sum(abs2(element(f) - get(old, f, 0) + get(new, f, 0)) - abs2(element(f)) for f in union(keys(old), keys(new)); init=0.0)
    end
    logψs = [logψ_flipped[flip] for flip in flips]
    
    # \sum_s | ⟨s′| H |s⟩ ⟨s|ψ⟩ |^2 / Z(s)
    # log(sum(probs .* exp.(2 .* real(logψs))))
    logprob = logsumexp(2 .* real(logψs) .+ log.(probs))
    return logprob
end
