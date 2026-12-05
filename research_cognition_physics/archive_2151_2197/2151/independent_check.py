"""One scalar-pair partial wave and the price of a second radial energy register."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction as F
from math import pi, sqrt
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def kinematics(m):
    heavy=sqrt(m*m+3)
    k=sqrt(heavy*heavy/4-m*m)
    high=2*sqrt(m*m+4*k*k)
    return {"m":round(m,12),"heavy_B":round(heavy,12),"on_shell_k":round(k,12),
            "cube_side":round(2*pi/k,10),"second_energy":round(high,12),
            "energy_rung":round(high-heavy,12)}


def two_uses(count, phase_rule):
    words=list(itertools.product((0,1),repeat=2))
    d=[[F() for _ in words] for _ in words]
    for row,s in enumerate(words):
        for col,t in enumerate(words):
            for r1,r2 in itertools.product(range(1,count),repeat=2):
                j=(r1+s[0],r2+s[1])
                k=(r1+t[0],r2+t[1])
                if phase_rule=="known" or (phase_rule=="shared" and sum(j)==sum(k)) or j==k:
                    d[row][col]+=F(1,4*count**2)
    success=sum(d[i][i] for i in range(4))
    mixed=d[1][1]+d[2][2]
    exchange=d[1][2]+d[2][1]
    return {"both_success":str(success),"success_and_one_of_each_energy":str(mixed),
            "signed_two_lab_swap_whole_input":str(exchange),
            "plus_one_whole_input":str((mixed+exchange)/2),
            "minus_one_whole_input":str((mixed-exchange)/2)}


def one_use(count, known):
    d=[[F() for _ in (0,1)] for _ in (0,1)]
    for s,t in itertools.product((0,1),repeat=2):
        for r in range(1,count):
            if known or r+s==r+t:
                d[s][t]+=F(1,2*count)
    q=d[0][0]+d[1][1]
    return {"herald_probability":str(q),"bell_given_herald":str(sum(map(sum,d))/(2*q))}


def finite_swaps(n):
    # Distinct one-heavy/tag and two-light sectors, plus leftover energy r.
    states=[(x,j) for x in range(4) for j in range(n+1)]
    u=np.eye(len(states))
    energies=[j+int(x==3) for x,j in states]
    for s in (0,1):
        for j in range(1,n+1):
            i=states.index((s,j))
            k=states.index((s+2,j-s))
            u[i,i]=u[k,k]=0
            u[i,k]=u[k,i]=1
    assert np.allclose(u.T@u,np.eye(len(states)))
    assert np.allclose(u@np.diag(energies),np.diag(energies)@u)
    assert np.allclose(u@u,np.eye(len(states)))


def compute():
    n=4
    finite_swaps(n)
    for counts in itertools.product(range(4),repeat=n):
        if not sum(counts):
            continue
        p=[F(x,sum(counts)) for x in counts]
        padded=[F(0)]+p+[F(0)]
        common=sum(min(x,y) for x,y in zip(p,p[1:]))
        assert common==1-sum(abs(x-y) for x,y in zip(padded,padded[1:]))/2
        assert common<=1-max(p)<=F(n-1,n)
    both={kind:two_uses(n,kind) for kind in ("known","shared","independent")}
    assert both["shared"]["signed_two_lab_swap_whole_input"]=="9/32"
    assert both["independent"]["signed_two_lab_swap_whole_input"]=="0"
    return {"cube_tuned_to_low_radial_shell":kinematics(1/1.00811342523),
            "finite_reference":{"rungs_initial":[1,2,3,4],"spent_accepted":[1,2,3],
                "known_phase_single":one_use(n,True),"unavailable_phase_single":one_use(n,False),
                "unflagged_known_phase_Bell":str((1+F(n-1,n))/2),
                "exact_rate_any_unknown_input_known_phase":"3/4",
                "two_fresh_business_inputs":both,
                "total_energy_multiplicities_for_the_shared_relative_preparation":[1,2,3,4,3,2,1]}}


if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("--check",action="store_true")
    opt=arg.parse_args()
    data=json.dumps(compute(),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    path=HERE/"independent_results.json"
    if opt.check:
        if path.read_text(encoding="utf-8")!=data:
            raise SystemExit("independent results differ")
    else:
        path.write_text(data,encoding="utf-8",newline="\n")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
