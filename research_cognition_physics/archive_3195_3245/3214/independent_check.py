"""Spin tags, restricted joint transfers, and a local nonexchange control on real diamond edges."""
from itertools import combinations
from pathlib import Path
import argparse
import json
import math
import runpy

import numpy as np


HERE=Path(__file__).resolve().parent
STARTER=runpy.run_path(str(HERE.parent/"3210"/"check.py"))
INPUT=STARTER["INP"]
SEED=STARTER["START"]
GATES=INPUT["hops_of_arrow_units"]
ARMS=[(3,21),(21,16),(6,21)]
TIMES=[2714433.72715,737490.763407,737490.763407]
G=.08
U=3.
EDGES=STARTER["EDGES"]
PORT_ID={p:i%4 for i,p in enumerate(EDGES)}
ZERO_NEIGHBOR={b:a for i,(a,b) in enumerate(EDGES) if i%4==0}


def fock_sign(start,end,other):
    lo,hi=sorted([start,end])
    return (-1)**sum(lo<x<hi for x in other)


def density_phase(start,end,other):
    a,b=sorted((start,end))
    return -1 if PORT_ID[a,b]==2 and ZERO_NEIGHBOR[b] in other else 1


def single_arm(bits, arm, spectator, fermionic, fake):
    req=GATES[arm]
    start,end=ARMS[arm]
    path=[start,43,end]
    fixed={spectator,34,63}
    assert len(fixed)==3 and fixed.isdisjoint(path)
    states=[bits]
    for i,j in req:
        states += [s^(1<<i)^(1<<j) for s in states]
    assert states[-1]==STARTER["swap"](bits,req)
    qs=[STARTER["charge"](s) for s in states]
    # Individual on-site spin tags are frozen, so every hopping matrix acts identically on them.
    dim=len(states)*3
    h=np.zeros((dim,dim))
    for n,(s,q) in enumerate(zip(states,qs)):
        for x,site in enumerate(path):
            k=n*3+x
            h[k,k]=sum(v*v for v in q)/2-U*sum(q[i]==-2 for i in fixed|{site})
            for b in range(len(req)):
                h[k,3*(n^(1<<b))+x]=G
            for y in range(3):
                if abs(y-x)!=1:continue
                alt=path[y]
                sign=fock_sign(site,alt,fixed) if fermionic else 1
                if fake:sign*=density_phase(site,alt,fixed)
                h[k,3*n+y]=G*sign
    assert np.array_equal(h,h.T)
    # Use the same energy zero at every opening, for all matter candidates.
    ev,vec=np.linalg.eigh(h-np.eye(dim)*h[0,0])
    amp=np.sum(vec[-1]*vec[0]*np.exp(-1j*ev*TIMES[arm]))
    return states[-1], amp


def histories(fermionic,fake):
    amplitudes=[]
    for order in [(0,1,2),(2,1,0)]:
        bits=SEED
        site_of=[3,6]
        total=1.+0j
        for arm in order:
            start,end=ARMS[arm]
            moving=site_of.index(start)
            bits,f=single_arm(bits,arm,site_of[1-moving],fermionic,fake)
            site_of[moving]=end
            total*=f
        amplitudes.append((site_of,total))
    assert amplitudes[0][0]==[16,21] and amplitudes[1][0]==[21,16]
    return np.array([x[1] for x in amplitudes])


def nonexchange(fermionic,fake):
    # Same four charges and U. The stationary 34 and 63 provide an even common background.
    sites=[6,16,33,43]
    assert 43 in STARTER["NB"][16] and 33 in STARTER["NB"][6] and 43 in STARTER["NB"][6]
    q=STARTER["charge"](SEED)
    assert [q[k] for k in sites]==[-2,0,0,0]
    two=list(combinations(sites,2))
    def make(gate,T):
        h=np.zeros((6,6))
        for i,p in enumerate(two):
            h[i,i]=-U*sum(q[k]==-2 for k in p)
            if len(set(p)&set(gate))!=1:continue
            first=next(iter(set(p)&set(gate)))
            dest=next(iter(set(gate)-{first}))
            other=next(iter(set(p)-{first}))
            s=fock_sign(first,dest,{other,34,63}) if fermionic else 1
            if fake:s*=density_phase(first,dest,{other,34,63})
            j=two.index(tuple(sorted([dest,other])))
            h[i,j]=s*G
        ev,vec=np.linalg.eigh(h)
        return (vec*np.exp(-1j*ev*T))@vec.T
    ta=2*math.pi*9/U
    tb=math.pi/math.sqrt(U**2+4*G**2)
    a,b=make([43,16],ta),make([6,33],tb)
    i,f=two.index((6,43)),two.index((16,33))
    uv=np.array([(b@a)[f,i],(a@b)[f,i]])
    predicted=math.sin(G*ta)**2 * (4*G**2/(U**2+4*G**2))
    assert np.max(abs(abs(uv)**2-predicted))<1e-13
    return dict(times=[ta,tb], bright=abs(sum(uv)/2)**2,dark=abs((uv[0]-uv[1])/2)**2,
                combined_correct_arrival=predicted,
                shots_for_a_success_with_probability_95pct=math.ceil(math.log(.05)/math.log1p(-predicted)))


def compute():
    result={}
    for name,f,sign in [("ordinary_hardcore",False,False),("fermion",True,False),
                        ("hardcore_with_density_phase",False,True)]:
        u,v=histories(f,sign)
        pred=1 if name=="ordinary_hardcore" else -1
        assert abs(v/u-pred)<1e-7
        cases={}
        for label,swap in [("triplet",1),("singlet",-1),("orthogonal_product",0),
                           ("separate_Bell_references",.5)]:
            base=(abs(u)**2+abs(v)**2)/4
            interference=swap*np.real(u.conjugate()*v)/2
            cases[label]=[max(0.,base+interference),max(0.,base-interference)]
        result[name]=dict(three_arm_history_success=abs(u)**2, signed_ratio=pred,
                          joint_bright_dark=cases, nonexchange=nonexchange(f,sign))
    P=result["fermion"]["three_arm_history_success"]
    assert .87<P<.88
    return dict(round=3214, per_arm_times=TIMES,U_over_Jzz=U, neutral_hopping_over_Jzz=G,
                models=result, correct_vs_wrong_Bell_pairings=[1.,.25],
                single_shot_optimal_direct_vs_crossed_Bell=(1+math.sqrt(3)/2)/2)


def tidy(val):
    if isinstance(val,dict):return {k:tidy(v) for k,v in val.items()}
    if isinstance(val,list):return [tidy(v) for v in val]
    if isinstance(val,float):return 0. if abs(val)<1e-14 else float(format(val,".7g"))
    return val


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    target=HERE/"independent_results.json"
    data=tidy(compute())
    if ap.parse_args().check:
        assert data==json.loads(target.read_text(encoding="utf-8"))
        print("3214 tagged exchange, square calibration and local counterfeit passed")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
