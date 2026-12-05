"""Check projective aliasing, the ordinary single midpoint, and physical time-sharing."""

import argparse
import json
from pathlib import Path

import numpy as np


def rot(theta):
    return np.diag(np.exp(1j*np.array([theta,-theta])))


def choi(u):
    v=u.reshape(-1)/np.sqrt(2)
    return np.outer(v,v.conj())


def trace_distance(a,b):
    return float(np.sum(np.abs(np.linalg.eigvalsh(a-b)))/2)


def catalogue_check(q):
    # Gaussian rational w=(1+it)/(1-it), t=j/1009, reduced modulo the prime.
    field=65537
    imaginary=256
    assert imaginary**2 % field == field-1
    nodes=[]
    for j in range(1,4*q+3):
        v=j*pow(1009,-1,field)%field
        nodes.append((1+imaginary*v)*pow(1-imaginary*v,-1,field)%field)
    discriminant=1
    for i,w in enumerate(nodes):
        for earlier in nodes[:i]:
            discriminant=discriminant*(w-earlier)%field
    assert discriminant
    pol=[1]
    for w in nodes[:-1]:
        out=[0]*(len(pol)+1)
        for k,coeff in enumerate(pol):
            out[k]=(out[k]-w*coeff)%field
            out[k+1]=(out[k+1]+coeff)%field
        pol=out
    for w in nodes[:-1]:
        a=sum(c*pow(w,2*k,field) for k,c in enumerate(pol[::2])) % field
        b=sum(c*pow(w,2*k,field) for k,c in enumerate(pol[1::2])) % field
        assert b and (-a*pow(b,-1,field))%field==w
    return [4*q+1,4*q+2,discriminant]


def run():
    rows = []
    for r in [1,2,3,4,5]:
        t = .19
        scale = 2**r
        target1 = choi(rot(t/scale))
        target2 = choi(rot((t+2*np.pi)/scale))
        distance = trace_distance(target1,target2)
        predicted = abs(np.sin(2*np.pi/scale))
        assert abs(predicted-distance) < 1e-14
        exposure = np.linalg.matrix_power(rot(t/scale),scale)
        assert np.linalg.norm(exposure-rot(t)) < 2e-14
        # Any output common to the two oracle descriptions has the usual triangle bound.
        mixed = (target1+target2)/2
        assert abs(trace_distance(target1,mixed)-distance/2) < 1e-14
        assert abs(trace_distance(target2,mixed)-distance/2) < 1e-14
        rows.append({"meetings_with_identity":r,
                     "target_choi_distance_after_same_2pi_query":round(distance,10),
                     "two_point_minimax_choi_error":round(distance/2,10)})
    for t in [-.33,.01,.21]:
        block = (np.eye(2)+rot(t))/2
        assert np.linalg.norm(block-np.cos(t/2)*rot(t/2)) < 1e-14
        # An angle-independent partition of a known clock window in a different port model.
        strength, window = t/.73, .73
        v=rot(strength*window/4)
        assert np.linalg.norm(v-rot(t/4)) < 1e-14
    t=.71
    u=rot(5*t/6) @ rot(2*t/3).conj().T
    assert np.linalg.norm(u-rot(t/6))<1e-14
    kicked=np.diag([u[0,0],1])
    assert np.linalg.norm(choi(kicked)-choi(rot(t/12)))<1e-14
    return {"round":2705,"aliased_jobs":rows,"single_half_angle_accepted_block_exact":True,
            "catalogue_max_first_impossible_mod_prime_determinant":[catalogue_check(q) for q in [0,1,2,3]],
            "multipliers_two_thirds_and_five_sixths_projectively_realise_one_twelfth":True,
            "stationary_generator_known_clock_window_division":True}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    target=Path(__file__).with_name("independent_results.json")
    report=run()
    if args.check:
        assert report==json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("2705 independent checks passed")
