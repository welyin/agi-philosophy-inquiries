"""Exact finite-ancestor emission counts and a downstream conserved-energy test."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def falling(n, k):
    return math.perm(n,k) if 0 <= k <= n else 0


def count_model(rails, i, f, h):
    m = sum(rails[0])
    assert len(rails) == len(i) == len(f) == 4
    assert all(sum(row)==m for row in rails)
    assert all(a!=b for a,b in zip(i,f))
    assert 0<=h<=m
    # Coefficient E[comb(N_i,r)comb(N_f,s)] from distinct specified addresses.
    @lru_cache(None)
    def choose_moment(r,s):
        if r+s>h:
            return F(0)
        numerator = falling(h,r+s)
        for row,a,b in zip(rails,i,f):
            numerator *= falling(row[a],r)*falling(row[b],s)
        denominator = falling(m,r+s)**4 * math.factorial(r)*math.factorial(s)
        return F(numerator,denominator)

    prob_dark = F(0)
    net = defaultdict(F)
    max_i = min(h,*(row[a] for row,a in zip(rails,i)))
    max_f = min(h,*(row[b] for row,b in zip(rails,f)))
    for r in range(max_i+1):
        for s in range(min(max_f,h-r)+1):
            coeff=choose_moment(r,s)
            prob_dark += coeff*(-1)**(r+s)
            # Expand [1+(z-1)/2]^Ni [1+(1/z-1)/2]^Nf at the calibrated half pulse.
            for a in range(r+1):
                for b in range(s+1):
                    net[a-b] += coeff*math.comb(r,a)*math.comb(s,b)*(-1)**(r+s-a-b)/2**(r+s)
    assert sum(net.values()) == 1 and min(net.values()) >= 0
    assert sum(q*p for q,p in net.items())==(choose_moment(1,0)-choose_moment(0,1))/2
    return prob_dark,net


def cold_balance(rails,h):
    cold = rails[1]
    assert cold==rails[2]
    m=sum(cold)
    # Distribution of the sum of h distinct cold cells, use integer multiplicities.
    weights=defaultdict(int)
    for b in range(min(h,cold[2])+1):
        for a in range(min(h-b,cold[1])+1):
            n0=h-a-b
            if n0<=cold[0]:
                weights[a+2*b]+=math.comb(cold[0],n0)*math.comb(cold[1],a)*math.comb(cold[2],b)
    total=math.comb(m,h)
    assert sum(weights.values())==total
    finite=F(sum(q*q for q in weights.values()),total**2)
    independent=np.array([1.])
    single=np.array(cold,dtype=float)/m
    for _ in range(h):
        independent=np.convolve(independent,single)
    assert abs(independent.sum()-1)<1e-11
    return finite,float(independent@independent)


def check_small():
    rows=[(1,2,0),(1,1,1),(1,1,1),(1,2,0)]
    i=(1,1,1,1)
    f=(0,2,2,0)
    arrangements=[set(itertools.permutations(sum(([n]*q for n,q in enumerate(row)),[]))) for row in rows]
    dark=0
    net=defaultdict(F)
    size=math.prod(len(a) for a in arrangements)
    for example in itertools.product(*arrangements):
        two=list(zip(*example))[:2]
        n,p=two.count(i),two.count(f)
        dark+=(n+p==0)
        for a in range(n+1):
            for b in range(p+1):
                net[a-b]+=F(math.comb(n,a)*math.comb(p,b),2**(n+p)*size)
    predicted,hist=count_model(rows,i,f,2)
    assert predicted==F(dark,size) and net==hist


def calculate(config):
    check_small()
    rails=config["counts_012"]
    i,f=config["active_i"],config["active_f"]
    m=sum(rails[0])
    assert config["pulse_pi_fraction"]=="1/4" and F(config["exchange_probability"])==F(1,2)
    def p(word):
        return math.prod(F(row[a],m) for row,a in zip(rails,word))
    pi,pf=p(i),p(f)
    windows=[]
    for h in config["address_windows"]:
        dark,net=count_model(rails,i,f,h)
        pre_zero,iid_zero=cold_balance(rails,h)
        windows.append({
            "h":h,
            "p_no_active_arrival":round(float(dark),12),
            "p_no_active_iid":round((1-float(pi+pf))**h,12),
            "p_no_net_exchange_at_end":round(float(net[0]),12),
            "mean_net_exchange_quanta":round(float(sum(t*v for t,v in net.items())),12),
            "p_negative_net_exchange":round(float(sum(v for t,v in net.items() if t<0)),12),
            "prob_zero_cold_output_energy_difference_fixed":round(float(pre_zero),12),
            "prob_zero_cold_output_energy_difference_iid":round(iid_zero,12),
        })
    energies=[sum(n*v for n,v in enumerate(row)) for row in rails]
    # Recalculate the old unnormalized witness directly from the distinct raw words.
    cuts=[]
    for mask in range(1,8):
        g=[v if mask&(1<<j) else w for j,(v,w) in enumerate(zip(i,f))]
        k=[w if mask&(1<<j) else v for j,(v,w) in enumerate(zip(i,f))]
        assert p(g)*p(k)==pi*pf
        cuts.append(math.sqrt(float(p(g)*p(k))))
    witness=abs(float(pi-pf))/2 - sum(cuts)
    assert witness>0
    pulse=(np.eye(2)-1j*np.array([[0,1],[1,0]]))/math.sqrt(2)
    reference=np.diag([float(pi),float(pf)])
    visits=[]
    for r in range(1,9):
        u=np.linalg.matrix_power(pulse,r)
        post=u@reference@u.conj().T
        visits.append(round(float(abs(post[0,1])-sum(cuts)),13))
        if r%2==0:
            assert abs(post[0,1])<1e-16
    np.testing.assert_allclose(np.linalg.matrix_power(pulse,8),np.eye(2),atol=1e-14)
    full=windows[-1]
    return {
        "round":2521,"N":m,"per_rail_exact_input_energy_over_gap":energies,
        "fixed_total_input_energy_over_gap":sum(energies),
        "fixed_input_longitudinal_moment_over_gap_times_spacing":energies[1]+energies[3],
        "raw_single_i_f_probabilities":[str(pi),str(pf)],
        "single_shipment_witness":round(witness,13),
        "same_unmeasured_inventory_witness_by_visit_1_to_8":visits,
        "average_active_arrivals_per_full_ancestor":round(float(m*(pi+pf)),12),
        "batches_for_95pct_one_or_more_active_if_independent":math.ceil(math.log(.05)/math.log(full["p_no_active_arrival"])),
        "window_predictions":windows,
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    data=(json.dumps(result,indent=2,sort_keys=True)+"\n").encode()
    file=HERE/"results.json"
    if args.check:
        if json.loads(data)!=json.loads(file.read_bytes()):
            raise SystemExit("2521 replay mismatch")
    else:
        file.write_bytes(data)
    print("2521 main",hashlib.sha256(data).hexdigest()[:12])
