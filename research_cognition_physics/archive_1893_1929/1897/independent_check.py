"""Triple material supply seen through physical pairs and a blinded finite audit."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
BITS = list(itertools.product([0, 1], repeat=3))
PAIRS = [(0, 1), (0, 2), (1, 2)]


def sign_law(which):
    if which == "shared":
        return np.array([.5 if len(set(b)) == 1 else 0 for b in BITS])
    if which == "independent":
        return np.ones(8)/8
    return np.array([.25 if sum(b)%2 == which else 0 for b in BITS])


def sign_moments(law):
    p = [sum(w*b[i] for b,w in zip(BITS,law)) for i in range(3)]
    pair = [sum(w*b[i]*b[j] for b,w in zip(BITS,law)) for i,j in PAIRS]
    third_parity = sum(w*(-1)**sum(b) for b,w in zip(BITS,law))
    return p,pair,third_parity


def all_bivariate_bounds(p, pairs):
    a,b,c = p
    ab,ac,bc = pairs
    return max(0,ab+ac-a, ab+bc-b, ac+bc-c), min(ab,ac,bc,1-sum(p)+sum(pairs))


def aggregate_bounds(mean, disagreement):
    return max(0,mean-disagreement), min(mean-disagreement/2,1-1.5*disagreement)


def physical_statistics(source,law):
    probs = np.real(source.diagonal(axis1=2,axis2=3))
    full = np.zeros([2,3]*3)
    signs_2q = [np.zeros((2,2,9,9),complex) for _ in PAIRS]
    for bits,weight in zip(BITS,law):
        # Original source index 0 is the minus/dark sign, index 1 plus/bright.
        src = [1-b for b in bits]
        full += weight*np.einsum("ij,kl,mn->ijklmn", *(probs[k] for k in src))
        for n,(i,j) in enumerate(PAIRS):
            for f,g in itertools.product(range(2), repeat=2):
                signs_2q[n][f,g] += weight*np.kron(source[src[i],f],source[src[j],g])
    thermal = np.zeros((2,2)*3)
    dirac_by_flag = np.zeros((2,2,2))
    for flags in itertools.product(range(2), repeat=3):
        for words in itertools.product(range(3), repeat=3):
            index=tuple(itertools.chain.from_iterable(zip(flags,words)))
            heat=tuple(itertools.chain.from_iterable(zip(flags,[int(x>0) for x in words])))
            thermal[heat]+=full[index]
            if words in [(1,1,1),(2,2,2)]:
                dirac_by_flag[flags]+=full[index]
    np.testing.assert_allclose(full.sum(),1,atol=2e-12)
    return (full[1,1,1,1,1,1],full[1,2,1,2,1,2]),thermal,dirac_by_flag,signs_2q


def guaranteed_binomial_count(n, prob, alpha):
    # Exact binomial recurrence at the integer candidate, evaluated in ordinary double.
    term = math.exp(n*math.log1p(-prob))
    cumulative = 0.
    for k in range(n+1):
        previous=cumulative
        cumulative+=term
        if cumulative > alpha:
            return k, previous, cumulative
        term *= (n-k)/(k+1) * prob/(1-prob)
    raise AssertionError("Invalid binomial CDF")


def clean(x):
    if isinstance(x,dict):
        return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),12)
    return x


def calculate():
    old=runpy.run_path(str(HERE.parent/"../archive_1818_1854/1840"/"check.py"))
    source=old["physical_inputs"]()
    actual={}
    saved=[]
    for state in [0,1,"independent","shared"]:
        law=sign_law(state)
        p,pair,parity=sign_moments(law)
        low,high=all_bivariate_bounds(p,pair)
        assert low-1e-12<=law[-1]<=high+1e-12
        np.testing.assert_allclose((1-2*sum(p)+4*sum(pair)-parity)/8,law[-1])
        rows,thermal,dirac,quantum_two=physical_statistics(source,law)
        np.testing.assert_allclose(rows, np.array([law[0],law[-1]])*(2/9)**3,atol=1e-12)
        actual[str(state)]={"signed_pair_marginals":pair,"all_dark_sharp_bounds_from_all_pairs":[low,high],
                            "signed_triple_parity":parity,"joint_six_111_and_222":list(rows),
                            "dirac_all_flags":dirac.sum(),"dirac_three_six":dirac[1,1,1]}
        if state in (0,1,"independent"):
            saved.append((thermal,dirac,quantum_two))
    for arr1,arr2 in itertools.combinations(saved,2):
        for a,b in zip(arr1,arr2):
            np.testing.assert_allclose(a,b,atol=1e-12)
    # Exhaust compressed extremizers at a finite grid and reconstitute both endpoint laws.
    for counts in itertools.product(range(6),repeat=4):
        n=sum(counts)
        if n==0:
            continue
        m=sum(k*x for k,x in enumerate(counts))/(3*n)
        e=2*(counts[1]+counts[2])/(3*n)
        L,U=aggregate_bounds(m,e)
        assert L-1e-12<=counts[3]/n<=U+1e-12
        for t in (L,U):
            nk=[1-1.5*e-t, 3*e-3*(m-t), 3*(m-t)-1.5*e, t]
            assert min(nk)>=-1e-12 and abs(sum(nk)-1)<1e-12
    N=12000
    observed=[5880,240,5880]
    score=(observed[2]-.5*observed[1])/N
    alpha=.005
    penalty=1.5*math.sqrt(math.log(1/alpha)/(2*N))
    guaranteed=math.ceil((score-penalty)*N)
    success=(2/9)**3
    count,tail,following=guaranteed_binomial_count(guaranteed,success,alpha)
    assert count==41 and tail < alpha < following
    return clean({"input_parity_families":actual,
       "indistinguishable_pair_quantum_flag_blocks_per_family":12,
       "identical_flag_and_excitation_bins":64,
       "frechet_perfect_or_near_public_bit_average_dark_half_mismatch_002":
           aggregate_bounds(.5,.02),
       "finite_batch": {"original_qualified_triples":N,"pair_observation_00_mixed_11":observed,
           "audit_score":score,"one_sided_hoeffding_half_budget":alpha,"audit_slack":penalty,
           "minimum_all_dark_triples":guaranteed,"conditional_three_source_material_hit_rate":success,
           "minimum_dark_six_hits_at_joint_99percent":count,
           "binomial_failure_at_reported_count":tail,"binomial_failure_at_count_plus_one":following},
       "three_local_routers_full_shared_symbol_222_rate_even_iid_odd":
            [0,4/729/8,4/729/4]})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    verify=parser.parse_args().check
    output=calculate()
    path=HERE/"independent_results.json"
    if verify:
        if output!=json.loads(path.read_bytes()):
            raise SystemExit("1897 independent source/audit mismatch")
        print("1897 independent",hashlib.sha256(json.dumps(output,sort_keys=True).encode()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
