"""Finite inventory, measured thermal compensation, and two material area readers."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
OUT=HERE/"independent_results.json"


def close(a,b):
    np.testing.assert_allclose(a,b,atol=5e-10,rtol=0)


def pulse(h,clock):
    vals,vec=np.linalg.eigh(h)
    return (vec*np.exp(-1j*clock*vals))@vec.conj().T


def compact(x):
    return np.around(np.asarray(x,dtype=float),10).tolist()


def pair_gate(u,px,py,dx,dy,beta):
    # In: two 4-leg shapes on each parent; out: 5 real six-leg shapes, archived seam.
    incoming=np.diag([1.]*4+[0.]*5)
    system=np.zeros((9,9),complex)
    system[:4,:4]=dy*np.eye(4)
    system[4:,4:]=dx*px+dy*py
    rates={}
    ranks={}
    for name,p,d in [("x",px,dx),("y",py,dy)]:
        out=np.zeros_like(system)
        out[4:,4:]=p
        rank=round(np.trace(p).real)
        t=np.zeros_like(system)
        t[4:,:4]=p@u/2
        gap=dy-d
        if gap>0:
            raising=np.array([[0,0],[1,0]])
            f=np.kron(t,raising)
            thermal=np.diag([1,math.exp(-beta*gap)])
            thermal=thermal/np.trace(thermal)
            hr=np.diag([0,gap])
        else:
            f=t.copy()
            thermal=np.eye(1)
            hr=np.zeros((1,1))
        one=np.eye(len(hr))
        coupling=f+f.conj().T
        total=np.kron(system,one)+np.kron(np.eye(9),hr)
        close(coupling@total,total@coupling)
        actual=pulse(coupling,math.pi/2)
        start=np.kron(incoming/4,thermal)
        end=actual@start@actual.conj().T
        up=np.trace(np.kron(out,one)@end).real
        increase=np.trace(np.kron(np.eye(9),hr)@(end-start)).real
        close(increase,up*gap)
        start=np.kron(out/rank,thermal)
        end=actual@start@actual.conj().T
        down=np.trace(np.kron(incoming,one)@end).real
        close(np.trace(np.kron(np.eye(9),hr)@(end-start)).real,-down*gap)
        close(up/down,rank*math.exp(beta*gap)/4)
        rates[name]=[up,down]
        ranks[name]=int(np.linalg.matrix_rank(p@u,tol=1e-9))
    # All parent directions perpendicular to t_y join their personal six-x partners only.
    _,_,right=np.linalg.svd(py@u,full_matrices=True)
    null=right.conj().T[:,1:]
    close(py@u@null,0)
    close(null.conj().T@u.conj().T@px@u@null,np.eye(3))
    return rates,ranks


def sector(k,weights,donor,rates):
    # Macro state: two host slots (0 four, 1 six-x, 2 six-y) and one donor bit.
    states=[v for v in itertools.product(range(3),range(3),range(2))
            if sum(h>0 for h in v[:2])+v[2]==k]
    transition=np.eye(len(states))
    for i,v in enumerate(states):
        for host in range(2):
            for sign,name in enumerate(["x","y"],1):
                w=list(v)
                if v[host]==0 and v[2]==1:
                    w[host],w[2]=sign,0
                    prob=rates[name][0]
                elif v[host]==sign and v[2]==0:
                    w[host],w[2]=0,1
                    prob=rates[name][1]
                else:
                    continue
                j=states.index(tuple(w))
                transition[i,j]+=prob/4
                transition[i,i]-=prob/4
    p=np.array([weights[a]*weights[b]*donor**d for a,b,d in states])
    p/=p.sum()
    close(p[:,None]*transition,(p[:,None]*transition).T)
    close(p@transition,p)
    eigen=np.linalg.eigvals(transition)
    assert sum(abs(eigen-1)<1e-10)==1 and min(np.diag(transition))>0
    one=np.zeros(3)
    both=zero=occupied=0.
    for mass,(a,b,d) in zip(p,states):
        one[a]+=mass
        both+=mass*(a>0 and b>0)
        zero+=mass*(a==0 and d==1)
        occupied+=mass*(a>0 and d==0)
    return one,both,np.array([zero,occupied]),len(states),sorted(abs(eigen),reverse=True)[1:]


def run():
    contact=runpy.run_path(str(STAGE/"../archive_1818_1854/1823/check.py"))
    spin=runpy.run_path(str(contact["HERE"]/contact["INPUTS"]["previous_boundary_code"]))
    fusion=runpy.run_path(str(STAGE/"1856/independent_check.py"))
    u=fusion["fusion_map"](spin["singlet_basis"](4),spin["singlet_basis"](6))
    old=runpy.run_path(str(STAGE/"1857/check.py"))
    _,py,relative=old["metric_and_dark_line"]()
    px=np.eye(5)-py
    dy=2*math.sqrt(2)
    dx=2*math.sqrt(1+1/1.1**2)
    beta=math.log(2.5)/dy
    x,y=np.exp(-beta*np.array([dx,dy]))
    close(relative,y/x)
    rates,ranks=pair_gate(u,px,py,dx,dy,beta)
    # Old three-level field. Its unexcited sector is an explicit spectator.
    active=(x+y)/(1+x+y)
    old_rates={"x":np.array(rates["x"])*active,"y":rates["y"]}
    weights=np.array([2.,4*x,y])
    donor=2*y
    ratio=(4*x+y)/(2*donor)
    cases=[sector(k,weights,donor,rates) for k in (0,1,2)]
    old_cases=[sector(k,weights,donor,old_rates) for k in (0,1,2)]
    for original,with_field in zip(cases,old_cases):
        for idx in (0,1,2):
            close(original[idx],with_field[idx])
    w=cases[1][0][1:].sum()/cases[2][0][1:].sum()
    alt=(1-w)*cases[0][0]+w*cases[2][0]
    close(alt,cases[1][0])
    alt_pair=(1-w)*cases[0][2]+w*cases[2][2]
    for chances in (cases[1][2],alt_pair):
        close(chances[1]/chances[0],ratio)
    p=alt[1:].sum()
    covariance=np.array([cases[1][1],w*cases[2][1]])-p*p
    survey=runpy.run_path(str(STAGE/"../archive_1818_1854/1828/check.py"))
    points=np.array(survey["SPEC"]["survey_vertices"],float)
    points[:,0]*=1.1
    area,_,_,_,_=survey["reconstruction"](points)
    assert covariance[0]<0<covariance[1]
    return {"x_y_gaps":compact([dx,dy]),"thermal_compensation_gap":compact(dy-dx),
            "p_x_thermal_excited":compact(1/(1+math.exp(beta*(dy-dx)))),
            "old_three_level_field_active_probability":compact(active),
            "undiscarded_old_field_x_rates":compact(old_rates["x"]),
            "old_field_second_largest_eigenvalue_abs":[None if len(v[4])==0 else compact(v[4][0]) for v in old_cases],
            "projected_fusion_ranks":ranks,"exchange_probabilities_given_prestate":
            {key:compact(arr) for key,arr in rates.items()},"formation_odds":compact(ratio),
            "stationary_host4_x_y_at_K1_and_in_mixture":compact(alt),
            "weight_of_K2_in_K0_K2_mixture":compact(w),"host_donor_exchange_pair_probabilities":
            [compact(cases[1][2]),compact(alt_pair)],"covariance_of_two_host_occupations":compact(covariance),
            "stretched_survey_four_area":compact(area),"covariance_of_two_clock_areas":
            compact(covariance*(area/2)**2),"fixed_K_macro_dimensions":[int(v[3]) for v in cases],
            "second_largest_markov_eigenvalue_abs":[None if len(v[4])==0 else compact(v[4][0]) for v in cases]}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        if result!=json.loads(OUT.read_bytes()):
            raise SystemExit("1858 independent mismatch")
    else:
        with OUT.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(result,indent=2)+"\n")
    print("1858 independent PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
