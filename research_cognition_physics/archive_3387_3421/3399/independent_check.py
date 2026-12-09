"""Two adjacent faces, two complete flavors. Sum the signed integer circulations."""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EDGES = ((0,1),(1,2),(3,4),(4,5),(0,3),(1,4),(2,5))


def matching_constant(k):
    total = 0.0
    for subset in range(1 << len(EDGES)):
        seen=set()
        for j,edge in enumerate(EDGES):
            if subset & (1<<j):
                if seen.intersection(edge):
                    break
                seen.update(edge)
        else:
            total += (-k*k)**subset.bit_count()
    return total


def run():
    k = .124
    h, j = .25, -.4
    d0 = matching_constant(k)
    short = k**4*(1-k*k)/d0
    outer = k**6/d0
    moves = [(1,0,short),(-1,0,short),(0,1,short),(0,-1,short),(1,1,outer),(-1,-1,outer)]
    total_step = sum(x[2] for x in moves)
    for a,b in ((.3,.4),(-1.2,.57),(1.7,1.2)):
        mat = np.eye(6,dtype=complex)
        for i,(src,dst) in enumerate(EDGES):
            phase = a if i==0 else b if i==1 else 0.0
            mat[src,dst] = -k*np.exp(1j*phase)
            mat[dst,src] = mat[src,dst].conjugate()
        check = d0*(1-2*short*(math.cos(a)+math.cos(b))-2*outer*math.cos(a+b))
        assert abs(np.linalg.det(mat)-check) < 2e-14
    coeff=defaultdict(float,{(0,0):1})
    last={(0,0):1.0}
    cutoff=10
    for _ in range(cutoff):
        fresh=defaultdict(float)
        for (u,v),w in last.items():
            for du,dv,z in moves:
                fresh[u+du,v+dv]+=w*z
        for pos,amplitude in fresh.items():
            coeff[pos]+=amplitude
        last=fresh
    norm=sum(a*a for a in coeff.values())
    prob={p:a*a/norm for p,a in coeff.items()}
    def coef2(u,v):
        return sum(a*coeff.get((u-i,v-j),0.0) for (i,j),a in coeff.items())/norm
    def work(left,right):
        diff=sum(p*(-2)*math.sin((left*u+right*v)/2)**2 for (u,v),p in prob.items())
        return -math.log1p(diff)
    def mixed(left,right):
        return work(left,right)-work(left,0)-work(0,right)
    moment=sum(u*v*p for (u,v),p in prob.items())
    face_cov=(coef2(1,-1)-coef2(1,1))/2
    w1=coef2(1,0)
    # Total length d across both factors. This also bounds omitted derivatives up to order 2.
    d=cutoff+1
    geometric=total_step*((d+1)/d)**2*(d+2)/(d+1)
    tail=d*d*(d+1)*total_step**d/(1-geometric)
    assert moment>0>face_cov and geometric<1
    return {"kappa":k,"two_faces_two_flavors":True,"angular_sources":[h,j],
            "determinant_matching_constant":d0,"series_absolute_step_sum":total_step,
            "unnormalized_second_moment_tail_less_than":tail,
            "opposite_end_same_flavor_curvature":moment,
            "opposite_end_different_flavor_curvature":-moment,
            "opposite_end_same_flavor_finite_work":mixed(h,j),
            "opposite_end_different_flavor_finite_work":mixed(h,-j),
            "oriented_flux_sine_covariance":face_cov,
            "free_unit_first_face_wilson":w1,
            "first_face_sine_derivative_under_single_tag_source":-w1/2,
            "second_face_sine_derivative_under_single_tag_source":0.0}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=run()
    out=HERE/"independent_results.json"
    if args.check:
        stored=json.loads(out.read_text(encoding="utf8"))
        assert data.keys()==stored.keys()
        for key,value in data.items():
            if isinstance(value,float):
                assert math.isclose(value,stored[key],rel_tol=2e-12,abs_tol=1e-39), key
            else:
                assert value==stored[key]
        print("3399 independent OK")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
