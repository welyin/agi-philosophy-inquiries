"""Fixed-energy thermal trades, random sampling without replacement, and timing."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT/path).read_text(encoding="utf-8"))


def thermal_states(p):
    words=list(itertools.product((0,1),repeat=6))
    prob={x:p**sum(x)*(1-p)**(6-sum(x)) for x in words}
    out=[]
    for target in (0,1):
        prepared={x:0. for x in words}
        flags=set()
        for x,weight in prob.items():
            active=all(x[i]+x[i+1]==1 for i in (0,2,4))
            flip=bool(active and ((x[0]^x[2]^x[4])!=target))
            y=x[:4]+(x[5],x[4]) if flip else x
            assert sum(y)==sum(x) and (y,flip) not in flags
            flags.add((y,flip))
            prepared[y]+=weight
        out.append(prepared)
    return prob,out


def marginal(law,positions):
    out=np.zeros(2**len(positions))
    for word,weight in law.items():
        i=0
        for j in positions:
            i=2*i+word[j]
        out[i]+=weight
    return out


def rank_nullity(n,k):
    words=[w for w in itertools.product((0,1),repeat=n) if sum(w)==k]
    tests=[()] + [(i,) for i in range(n)] + list(itertools.combinations(range(n),2))
    data=np.array([[all(w[j] for j in idx) for w in words] for idx in tests],float)
    return len(words)-int(np.linalg.matrix_rank(data))


def window(p,theta,transfer):
    # All three probes start low; a true excitation is transferred with probability transfer.
    a=theta*transfer**3
    b=transfer*p
    tv=0.
    losses=[]
    for k in range(4):
        central=b**k*(1-b)**(3-k)
        pos,neg=central+(-1)**(3-k)*a, central-(-1)**(3-k)*a
        tv+=math.comb(3,k)*a
        # Compute 1-B exactly as a sum of positive terms to avoid cancellation.
        diff=2*a/(math.sqrt(pos)+math.sqrt(neg))
        losses.append(math.comb(3,k)*diff*diff/2)
    logb=math.log1p(-math.fsum(losses))
    target=.05
    need=math.log(4*target*(1-target))/(2*logb)
    sufficient=math.log(2*target)/logb
    return {"transfer":transfer,"all_three_up_plus":b**3+a,"all_three_up_minus":b**3-a,
            "all_three_up_half_separation":a,"full_three_probe_total_variation":tv,
            "equal_prior_5percent_samples_necessary_real":need,"sufficient_real":sufficient}


def main():
    local=read("inputs.json")
    p=read("../1866/results.json")["p"]
    r=1/read("../1870/inputs.json")["boost_normalization"]
    full_swap=read("../1865/results.json")["detuned"]["pi_over_2g_optional_1863_geom_time"]
    duration=r*(local["record_deadline_rapidity"]-local["contact_start_rapidity"])
    transfer=math.sin(math.pi*duration/(2*full_swap))**2
    registered_transfer=math.sin(math.pi*local["proper_contact_duration"]/(2*full_swap))**2
    old=read("results.json")
    assert np.isclose(registered_transfer,old["local_thermometer"]["gate_transfer"])
    assert all(x["total_number_with_probability_one"]==2 for x in old["two_materials"].values())
    baseline,family=thermal_states(p)
    theta=(p*(1-p))**3
    ratios=[]
    for law in family:
        for idx in itertools.combinations(range(6),2):
            assert np.allclose(marginal(law,idx),marginal(baseline,idx))
        for k in range(7):
            assert np.isclose(sum(w for x,w in law.items() if sum(x)==k),
                              math.comb(6,k)*p**k*(1-p)**(6-k))
        dist=marginal(law,(0,2,4))
        ratios.append(dist[-1]/dist[0])
    assert np.allclose(ratios,[(p**3-theta)/((1-p)**3+theta),(p**3+theta)/((1-p)**3-theta)])
    for n in range(2,6):
        assert all(rank_nullity(n,k)==0 for k in range(n+1))
    # Purity on two independently prepared copies with aligned, possibly unnamed, sites.
    purities=[sum(a*a for a in law.values()) for law in [baseline,*family]]
    assert np.allclose(np.array(purities[1:])-purities[0],8*theta**2)
    return {"p":p,"receipt_window_proper":duration,"full_swap_proper":full_swap,
            "single_odds":p/(1-p),"blind_pair_odds":(p/(1-p))**2,
            "named_three_net_odds_minus_Gibbs_plus":[ratios[0],(p/(1-p))**3,ratios[1]],
            "K3_configuration_weight_theta":theta,"preparation_blank_flipped":4*theta,
            "two_copy_purity_Gibbs_minus_plus":purities,"rank_nullity_fixed_K3_six_sites":rank_nullity(6,3),
            "blind_four_slot_pair_up_down_conditional_capacities":[1/6,1/6],
            "actual_0p10_gate":window(p,theta,registered_transfer),
            "finite_read":window(p,theta,transfer),"ideal_long_or_projective_read":window(p,theta,1.)}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    return float(f"{x:.10g}") if isinstance(x,(float,np.floating)) else x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    obj=clean(main())
    data=(json.dumps(obj,ensure_ascii=False,indent=2)+"\n").encode()
    if args.check:
        if obj!=read("independent_results.json"):
            raise SystemExit("stored results differ")
    else:
        (ROOT/"independent_results.json").write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
