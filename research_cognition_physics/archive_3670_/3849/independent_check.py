"""A global echo with a partial or complete intermediate occupation record."""
from pathlib import Path
from itertools import combinations
import argparse
import json
import math
import numpy as np

ROOT=Path(__file__).resolve().parent
I=json.loads((ROOT/"independent_inputs.json").read_text(encoding="utf8"))


def paths(n, cap):
    layers=[[0]]
    indices=[0]
    high=[]
    low=[]
    for k in range(1,cap+1):
        previous={m:indices[-1]+j for j,m in enumerate(layers[-1])}
        row=[]
        start=indices[-1]+len(layers[-1])
        indices.append(start)
        for free in combinations(range(n-k),k):
            occupied=[z+j for j,z in enumerate(free)]
            mask=sum(1<<z for z in occupied)
            for z in occupied:
                high.append(start+len(row))
                low.append(previous[mask^(1<<z)])
            row.append(mask)
        layers.append(row)
    counts=[len(x) for x in layers]
    return np.array(low),np.array(high),indices,counts


def evolution(n,cap,theta,degree,validate=False):
    low,high,start,counts=paths(n,cap)
    dim=sum(counts)
    def apply(x):
        return np.bincount(low,weights=x[high],minlength=dim)+np.bincount(high,weights=x[low],minlength=dim)
    term=np.zeros(dim)
    term[0]=1
    out=term.astype(complex)
    for j in range(1,degree+1):
        term=apply(term)*(theta/j)
        out+=(-1j)**j*term
    if validate:
        matrix=np.stack([apply(r) for r in np.eye(dim)])
        vals,vecs=np.linalg.eigh(matrix)
        ex=vecs@(np.exp(-1j*theta*vals)*vecs[0,:])
        assert np.linalg.norm(ex-out)<1e-12
    assert abs(np.linalg.norm(out)-1)<1e-11
    prob=abs(out)**2
    bins=np.array([prob[s:s+k].sum() for s,k in zip(start,counts)])
    return {"histogram_by_dimer_count":list(bins),
            "between_total_count_record_return":float(bins@bins),
            "between_site_pattern_record_return":float(prob@prob),
            "no_record_return":1.,
            "direct_computational_states":dim}


def compute():
    n=json.loads((ROOT/I["prior"]).read_text(encoding="utf8"))["matter_sites"]
    t,cap,deg=I["theta"],I["max_active_dimers"],I["taylor_degree"]
    evolution(8,4,t,deg,True)
    data=evolution(n,cap,t,deg)
    # The n-2j monomer sites admit at most max(n-2j-1,0) adjacent pairs.
    couplings=[math.sqrt((j+1)*max(n-2*j-1,0)) for j in range(cap+1)]
    cutoff_error=math.prod(couplings)*t**(cap+1)/math.factorial(cap+1)
    series_error=((n-1)*t)**(deg+1)/math.factorial(deg+1)
    # State is exact up to the cutoff error and a normalized series correction.
    ecut=2*(cutoff_error+2*series_error)
    calibration=I["control_budget"]
    control_error=(2*n*abs(t)*calibration["residual_mass_over_kappa"] +
                   n/4*calibration["pulse_angle_error_for_dimer_radian"])
    diff=data["between_total_count_record_return"]-data["between_site_pattern_record_return"]
    gap=diff-2*(ecut+control_error)
    assert gap>0
    return {"n":n,"at_declared_time":data,"cut_state_norm_error":cutoff_error,
            "finite_matrix_series_norm_error":series_error,
            "ideal_collision_probability_absolute_error":ecut,
            "each_return_probability_mass_pulse_error":control_error,
            "minimum_return_probability_gap_between_two_copy_models":gap,
            "midpoint_test_sufficient_trials_each_candidate_error_leq_0p05":
                math.ceil(2*math.log(20)/gap**2)}


def agrees(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(agrees(v,b[k]) for k,v in a.items())
    if isinstance(a,list):return len(a)==len(b) and all(agrees(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-10)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    obj=compute()
    dest=ROOT/"independent_results.json"
    if args.check:
        assert agrees(obj,json.loads(dest.read_text(encoding="utf8")))
    else:
        dest.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf8")
    print("3849 global echo, intermediate-record resolution and cutoff checked")
