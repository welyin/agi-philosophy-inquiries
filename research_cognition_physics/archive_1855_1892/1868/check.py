"""A public address message and a coherent material decoder, in bits."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text(encoding="utf-8"))


def binomial(n,p):
    # lgamma avoids underflow in the tails at n=1024.
    mass = np.array([math.exp(math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)
                              + k*math.log(p)+(n-k)*math.log1p(-p)) for k in range(n+1)])
    return mass / math.fsum(mass)


def grouped_single_success(n,p,bits):
    bins = min(n,2**bits)
    small,extra = divmod(n,bins)
    return ((bins-extra)*(-math.expm1(small*math.log1p(-p)))
            + extra*(-math.expm1((small+1)*math.log1p(-p))))/(n*p)


def thermal_address_rates(n,p):
    missing = math.fsum(prob*math.log2(1+l) for l,prob in enumerate(binomial(n-1,p)))
    raw = int(math.log2(n))
    return {"raw_bits":raw,"public_rate_bits":missing,"hidden_material_entropy_gain_bits":raw-missing,
            "single_use_best_MAP_address_success_by_public_bits":
                {str(b):grouped_single_success(n,p,b) for b in range(raw+1)}}


def finite_binary(n,m,masses):
    # A random m-by-n binary syndrome restricted to e erased address bits.
    # rank rises with probability 1-2^(rank-m) when one random column is added.
    ranks = np.arange(m+1,dtype=float)
    stays = np.exp2(ranks-m)
    rank_law = np.zeros(m+1)
    rank_law[0] = 1.
    ensemble_err,converse = [],[]
    for e,weight in enumerate(masses):
        upto = min(e,m)+1
        conditional_err = np.dot(rank_law[:upto],-np.expm1((ranks[:upto]-e)*math.log(2)))
        ensemble_err.append(weight*conditional_err)
        converse.append(weight*(-math.expm1((m-e)*math.log(2))) if e>m else 0.)
        rise = rank_law*(1-stays)
        rank_law *= stays
        rank_law[1:] += rise[:-1]
    lower, upper = math.fsum(converse), math.fsum(ensemble_err)
    assert lower <= upper + 1e-14
    return {"all_codes_block_error_lower":lower,"random_binary_code_expected_MAP_error":upper,
            "some_fixed_code_joint_trace_distance_upper":math.sqrt(max(0,2*upper-upper**2))}


def bounds_crossing(n,masses,target,field):
    lo,hi=0,n
    while lo<hi:
        mid=(lo+hi)//2
        if finite_binary(n,mid,masses)[field] <= target:
            hi=mid
        else:
            lo=mid+1
    return lo


def small_purification(p):
    # Two deliveries, each word (W,B0,B1). Private R purifies all four heat bits.
    js = list(itertools.product((0,1),repeat=2))
    bits = list(itertools.product((0,1),repeat=4))
    weights = np.array([p**sum(x)*(1-p)**(4-sum(x)) for x in bits])
    errors, overlaps, distances = [],[],[]
    for jword in js:
        original_parity = jword[0]^jword[1]
        target, actual = {},{}
        for old,pr in zip(bits,weights):
            orig = [[1,*old[:2]],[1,*old[2:]]]
            mid = [w.copy() for w in orig]
            for w,j in zip(mid,jword):
                w[0],w[1+j] = w[1+j],w[0]
            candidates = [c for c in js if (c[0]^c[1])==original_parity and
                          all(w[1+k]==1 for w,k in zip(mid,c))]
            guess = candidates[0]  # fixed, known tie-breaking, no hidden Y stored
            restored = [w.copy() for w in mid]
            for w,j in zip(restored,guess):
                w[0],w[1+j] = w[1+j],w[0]
            target[(jword,tuple(map(tuple,orig)),old)] = math.sqrt(pr)
            actual[(guess,tuple(map(tuple,restored)),old)] = math.sqrt(pr)
        ov = math.fsum(a*actual.get(key,0.) for key,a in target.items())
        overlaps.append(ov)
        errors.append(1-ov)
        distances.append(math.sqrt(max(0.,1-ov*ov)))
        assert np.isclose(sum(v*v for v in actual.values()),1)
    eps = float(np.mean(errors))
    assert np.isclose(eps,p*p/2)
    return {"parity_one_bit_MAP_error":eps,
            "overlaps_for_true_addresses_00_01_10_11":overlaps,
            "mean_trace_distance_before_classical_read":float(np.mean(distances)),
            "general_trace_distance_bound":math.sqrt(2*eps-eps**2),
            "full_Y_directly_recorded_even_with_correct_J_max_entanglement_fidelity":float(np.dot(weights,weights))}


def compute():
    cfg=read("inputs.json")
    original=read(cfg["material"])
    geometry=read(cfg["geometry"])
    p=original["p"]
    n=cfg["large_binary_batches"]
    masses=binomial(n,p)
    rates={str(k):thermal_address_rates(k,p) for k in cfg["addresses"]}
    for k in cfg["addresses"]:
        old=next(row for row in original["rows"] if row["size"]==k)
        assert math.isclose(rates[str(k)]["public_rate_bits"]*math.log(2),
                            old["address_given_depot_nats"],abs_tol=1e-10)
    prob=original["named_store"]["prob_paid_given_raw"]
    step=original["gap_KG"]
    assert math.isclose(step,geometry["retuned"]["proper_gaps_a_b_KG"][0],abs_tol=1e-10)
    return {"p":p,"delta_KG":step,"asymptotic_paid":rates,"N64_bits_per_raw_trial_if_ready":
            prob*rates["64"]["public_rate_bits"],"small_N2_coherent_parity":small_purification(p),
            "N2_large_batch":{str(m):finite_binary(n,m,masses) for m in cfg["public_bits_for_large_batch"]},
            "N2_min_public_bits_at_declared_block_error_converse_and_existence":
                [bounds_crossing(n,masses,cfg["target_binary_block_error"],field) for field in
                 ("all_codes_block_error_lower","random_binary_code_expected_MAP_error")]}


def clean(obj):
    if isinstance(obj,dict):
        return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [clean(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return float(f"{obj:.10g}")
    return obj


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    obj=clean(compute())
    raw=(json.dumps(obj,indent=2,ensure_ascii=False)+"\n").encode()
    if args.check:
        if obj != read("results.json"):
            raise SystemExit("recorded output differs")
    else:
        (ROOT/"results.json").write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
