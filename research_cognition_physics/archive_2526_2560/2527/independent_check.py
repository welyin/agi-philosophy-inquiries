"""Recompute all public heat branches on the four-address F=1 code."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def direct(x):
    a,b=math.sqrt(1-x),-1j*math.sqrt(x)
    results=[]
    all_grams=np.zeros((4,4),dtype=complex)
    for t in range(5):
        rows=list(itertools.combinations(range(4),t))
        m=np.asarray([[b**(t+1-2*(j in row))*a**(3-t+2*(j in row))
                       for j in range(4)] for row in rows])
        gram=m.conj().T@m
        all_grams+=gram
        eig=np.linalg.eigvalsh(gram)
        results.append(max(0,float(eig[0])))
    assert np.allclose(all_grams,np.eye(4),atol=2e-14)
    return results


def analytic(x):
    y=1-x
    return [0,y*y*min(1,(1-4*x)**2),
            x*y*min(2,6*(1-2*x)**2),
            x*x*min(1,(1-4*y)**2),0]


def compute():
    xs=[0,.1,.2,.25,.4,.49,.5,.51,.6,.75,.8,.9,1]
    samples=[]
    for x in xs:
        theory=analytic(x)
        calculated=direct(x)
        assert np.allclose(theory,calculated,atol=1e-13)
        samples.append({"transfer_probability":x,"max_exact_yield_by_public_t":theory,
                        "sum_on_fixed_L4_F1_sector":sum(theory)})
    r=.96
    # Simulate the tagged four-address post-measurement channel on a Bell pair.
    bell=np.eye(4,dtype=complex).reshape(16)/2
    inp=np.outer(bell,bell.conj())
    pinched=np.zeros_like(inp)
    for j in range(4):
        idx=np.arange(4*j,4*j+4)
        pinched[np.ix_(idx,idx)]=inp[np.ix_(idx,idx)]
    out=r*inp+(1-r)*pinched
    overlap=float((bell.conj()@out@bell).real)
    assert abs(overlap-(1+3*r)/4)<1e-12
    return {"four_address_branch_check":samples,
            "endpoint_weak_address_tag":{"environment_overlap":r,
              "Bell_overlap_after_best_deterministic_compensation":overlap,
              "all_first_return_heat_branches_weight_on_L4_F1":.5,
              "max_exact_heralded_arbitrary_return_from_these_branches":0}}


def rounded(x):
    if isinstance(x,dict): return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list): return [rounded(v) for v in x]
    if isinstance(x,float): return round(x,11) or 0.0
    return x


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    raw=(json.dumps(rounded(compute()),indent=2,sort_keys=True)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=raw: raise SystemExit("stored results differ")
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
