"""Finite exact partner threshold to prepare a stationary constrained entropy reference."""
import argparse
import cmath
import hashlib
import json
import math
from fractions import Fraction as F
from itertools import product
from pathlib import Path

import numpy as np

from join_thermal import verify as verify_join


def ent(rho):
    return sum(-x*math.log(x) for x in np.linalg.eigvalsh(rho) if x>1e-14)


def close_triangle(a,b,c):
    # a + b exp(ix) + c exp(iy) = 0.
    x=math.acos(float((c*c-a*a-b*b)/(2*a*b)))
    y=cmath.phase(-(float(a)+float(b)*cmath.exp(1j*x)))
    return x,y


def run(spec):
    t,s=map(F,spec["per_address"])
    ma,mb=spec["dimensions"]
    u,v=ma*t,mb*s
    assert u>v and u+v==1
    thresholds=[]
    for n in range(1,spec["max_checked_partners"]+1):
        max_word=u**n
        thresholds.append(max(F(0),2*max_word-1))
    n=next(k for k,x in enumerate(thresholds,start=1) if x==0)
    assert n==5
    p0,p1=u**n,n*u**(n-1)*v
    prest=1-p0-p1
    x,y=close_triangle(p0,p1,prest)
    coeff=[]
    for word in product(range(2),repeat=n):
        hot=sum(word)
        weight=u**(n-hot)*v**hot
        selected=0 if hot==0 else x if hot==1 else y
        coeff.append([math.sqrt(float(u*weight)),math.sqrt(float(v*weight))*cmath.exp(1j*selected)])
    psi=np.array(coeff).T
    rho=psi@psi.conj().T
    assert np.linalg.norm(rho-np.diag([float(u),float(v)]))<1e-12
    # The partner states remain distinguishable as *joint* states, while each word probability stays put.
    expected=np.array([float(u**(n-sum(w))*v**sum(w)) for w in product(range(2),repeat=n)])
    assert np.allclose(np.sum(abs(psi)**2,axis=0),expected)
    du=float(spec["incremental_coherence_holdout"])
    test=rho.copy()
    test[0,1]=test[1,0]=du
    deficit=ent(rho)-ent(test)
    eigen=np.linalg.eigvalsh(test)
    rel=float(eigen@np.log(eigen)-float(u)*math.log(float(u))-float(v)*math.log(float(v)))
    assert abs(deficit-rel)<1e-12
    # Joint thermal microstates with inherited block degeneracies; this is a conditional comparison.
    fixed_pop_derivative=math.log(float(u/v))
    full_derivative=fixed_pop_derivative+math.log(mb/ma)
    beta_delta=math.log(float(t/s))
    assert abs(full_derivative-beta_delta)<1e-12
    return {"reusing_the_same_five_after_acceptance":verify_join(u,v,x,y),
            "minimum_independent_partners_with_unit_modulus_diagonal_control":n,
            "normalized_residual_joint_n1_to_n8":[str(x) for x in thresholds],
            "normalized_residual_best_pairwise_at_five":str((u-v)**n),
            "three_clock_classes_weights":list(map(str,[p0,p1,prest])),
            "clock_phases_radians":[0,round(x,12),round(y,12)],
            "reference_purity":str(u*u+v*v),
            "reference_entropy_nats":round(ent(rho),12),
            "entropy_deficit_at_test_coherence":round(deficit,12),
            "worst_coherence_if_phase_error_bounded":round(math.sqrt(float(u*v))*spec["clock_phase_error_rad"],12),
            "coarse_population_entropy_slope":round(fixed_pop_derivative,12),
            "with_physical_block_multiplicity_slope":round(full_derivative,12)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    data=run(json.loads((root/"inputs.json").read_text(encoding="utf-8")))
    path=root/"results.json"
    if args.check:
        assert data==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()[:12])
