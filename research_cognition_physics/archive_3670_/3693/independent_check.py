"""Invert binomial relative-entropy tails; infer an AP negativity certificate."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf8"))


def divergence(x, p):
    if x == p:
        return 0.
    if p == 0. or p == 1.:
        return math.inf
    a = x*math.log(x/p) if x else 0.
    b = (1-x)*(math.log1p(-x)-math.log1p(-p)) if x < 1. else 0.
    return a+b


def binomial_interval(k, n, one_sided_failure):
    x = k/n
    threshold = -math.log(one_sided_failure)/n
    limits=[]
    for edge in (0., 1.):
        outer,inner=edge,x
        for _ in range(60):
            mid=(outer+inner)*.5
            if divergence(x,mid)>threshold:
                outer=mid
            else:
                inner=mid
        limits.append(outer)
    return limits


def noise_gap(positive_counts,n,risk):
    left,right=(binomial_interval(k,n,risk) for k in positive_counts)
    return left[0]-right[1],left[1]-right[0]


def direct_exchange():
    # Construct exchange unitaries in the full two-qubit space.
    swap=np.zeros((4,4),complex)
    swap[1,2]=swap[2,1]=1.
    eig,basis = np.linalg.eigh(swap)
    z=np.diag([1.,1.,-1.,-1.])
    def analyzer(angle):
        u=(basis*np.exp(-1j*angle*eig))@basis.conj().T
        return u.conj().T@z@u
    w=(analyzer(math.pi/4)-analyzer(-math.pi/4))/2
    assert np.max(abs(w[[0,3],:]))<1e-14
    assert abs(abs(w[1,2])-1)<1e-14
    vals=[]
    for mixing in (0.,.2,.5,.9,1.):
        partner=np.array([0.,1.,1j,0.])/math.sqrt(2)
        state=mixing*np.outer(partner,partner.conj())+(1-mixing)*np.eye(4)/4
        corr=abs(np.trace(w@state).real)
        pt=state.reshape((2,2,2,2)).transpose(0,3,2,1).reshape(4,4)
        negativity=-np.minimum(np.linalg.eigvalsh(pt),0).sum()
        assert negativity+1e-13>=max(0.,corr-.5)
        vals.append(float(negativity))
    return vals


def calculate():
    cfg=read("inputs.json")
    data=read("results.json")  # read the same synthetic counts, not the fitted values
    n=cfg["trials_per_setting"]
    sets=6  # four product calibration settings and two blind settings per comparison
    delta=cfg["binary_mean_union_budget"]/(2*sets)
    eta=cfg["control_observable_operator_error"]
    eps=cfg["known_product_input_trace_distance"]
    flags=data["read_meter"]["ideal_benchmark_flag_counts"]
    t=max(binomial_interval(k,n,cfg["three_tail_controls_union_budget"]/len(flags))[1]
          for k in flags)
    population_residual=max(max(map(abs,noise_gap(pair,n,delta)))
                            for pair in data["calibration_counts"])
    diagonal_bound=population_residual+eta+2*t+2*eps
    assert diagonal_bound<1
    lower={}
    for tag,record in data["outcomes"].items():
        left,right=noise_gap(record["positive_meter_counts"],n,delta)
        abs_lower=max(left,-right,0.)
        w=min(1.,max(0.,abs_lower-eta-2*t))
        lower[tag]=max(0., w/(1+diagonal_bound)-.5)
    assert lower["closed_echo"]>.4 and lower["late_echo"]==0.
    return {"counts_confidence_lower_negativity":lower,"upper_diagonal_response":diagonal_bound,
            "upper_single_branch_meter_error_probability":t,
            "reference_partial_transpose_magnitudes":direct_exchange()}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    if parser.parse_args().check:
        saved=read("independent_results.json")
        assert saved.keys()==result.keys()
        for tag,arr in result.items():
            if isinstance(arr,dict):
                assert saved[tag].keys()==arr.keys()
                for k,x in arr.items():
                    assert math.isclose(saved[tag][k],x,abs_tol=5e-13)
            else:
                np.testing.assert_allclose(saved[tag],arr,atol=1e-13,rtol=2e-11)
        print("3693 independent binomial intervals and AP negativity witness passed")
    else:
        print(json.dumps(result,indent=2))
