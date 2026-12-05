"""Check the finite thermal-area challenge, including noncommuting sources."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def gibbs_from_log(matrix):
    eig, vec=np.linalg.eigh(matrix)
    weights=np.exp(eig-eig.max())
    return (vec*(weights/weights.sum()))@vec.conj().T


def matrix_log(matrix):
    eig,vec=np.linalg.eigh(matrix)
    return (vec*np.log(eig))@vec.conj().T


def tested(h, area, t):
    # h already includes beta, area the fixed s; the unimportant normalizer is removed.
    r=h-area
    left,right=-h+t*h,-h+t*area
    rho=gibbs_from_log(left)
    sigma=gibbs_from_log(right)
    j=np.trace((rho-sigma)@r).real
    sym=np.trace((rho-sigma)@(matrix_log(rho)-matrix_log(sigma))).real
    assert abs(sym-t*j)<1e-10
    eig=np.linalg.eigvalsh(r)
    spread=float(eig[-1]-eig[0])
    intervals=np.r_[np.linalg.eigvalsh(left),np.linalg.eigvalsh(right)]
    mu=math.exp(intervals.min()-intervals.max())/len(h)
    assert j/t>=mu*sum((eig-eig.mean())**2)-1e-11
    if t==1.0:
        assert np.allclose(rho,np.eye(len(h))/len(h))
        assert np.allclose(sigma,gibbs_from_log(-r))
        d=len(h)
        bound=spread*(1-math.exp(-spread))/(d*(d-1+math.exp(-spread)))
        assert j>=bound-1e-11
        if d==2:
            assert abs(j-spread*math.tanh(spread/2)/2)<1e-12
    return float(j),spread


def evaluate():
    rng=np.random.default_rng(2746)
    checks=0
    for d in [2,3,5]:
        for _ in range(16):
            h=np.diag(rng.uniform(0.1,1.9,d))
            raw=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
            frame=np.linalg.qr(raw)[0]
            area=(frame*rng.uniform(0.2,2.4,d))@frame.conj().T
            assert np.linalg.norm(h@area-area@h)>1e-6
            for t in (0.12,0.64,1.0):
                tested(h,area,t)
                checks+=1
    t=0.5
    rare=[]
    for small in (1e-4,1e-12,1e-24):
        tau=np.array([1-2*small,small,small])
        h=np.diag(-np.log(tau))
        r=np.diag([0,1.,-1.])
        j,spread=tested(h,h-r,t)
        u=(small/(1-2*small))**(1-t)
        exact=2*u*math.sinh(t)/(1+2*u*math.cosh(t))
        assert abs(j-exact)<1e-12 and spread==2
        j_cancel,_=tested(h,h-r,1.0)
        rare.append({"population":small,"half_challenge_J":float(f"{j:.11g}"),
                     "unit_challenge_J":round(j_cancel,10)})
    return {"round":2746,"noncommuting_exact_relative_entropy_tests":checks,
            "rare_level_examples_oscillation_two":rare,
            "unit_challenge_gap_in_two_levels":"D tanh(D/2)/2",
            "dimension_2_3_5_unit_challenge_checked_without_minimum_population":True}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    file=HERE/"independent_results.json"
    if args.check:
        assert file.read_bytes()==raw
    else:
        file.write_bytes(raw)
    print("2746 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
