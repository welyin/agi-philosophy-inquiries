"""Independent cubic threshold via imaginary time, a rank-one crossing and a bound pole."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def transferred_block(layout):
    # Build tagged states and the two photon partners directly from the published 2935 input.
    d=json.loads((HERE.parent/"2935"/"inputs.json").read_bytes())
    q=2*math.pi*d["mode"]/d["length"]
    p=2*math.pi*d["support_momentum_index"]/d["length"]
    states=[s for s in itertools.product(range(3),repeat=2) if layout!="hard" or s!=(2,2)]
    h=np.zeros((len(states),len(states)))
    for i,state in enumerate(states):
        n1,n2,aux=[state.count(k) for k in range(3)]
        h[i,i]=(p-(n1-n2)*q)**2/(2*d["support_mass"])+n2*d["initial_g2_energy"]+aux*d["excitation_detuning"]
        for j in range(2):
            leg=state[j]
            candidate=list(state)
            candidate[j]=2
            target=tuple(candidate)
            if leg==2 or target not in states:
                continue
            k=states.index(target)
            rate=d["leg_half_gaps"][leg]*math.sqrt((2+state.count(leg))/3)
            second=math.sqrt(1+aux) if layout=="harmonic" else 1.
            h[i,k]=h[k,i]=rate*second
    h-=h[0,0]*np.eye(len(states))
    return h[1:,1:],h[1:,0]


NODES,WEIGHTS=np.polynomial.legendre.leggauss(100)


def integrate(fun,low,high):
    u=(high-low)*NODES/2+(high+low)/2
    return (high-low)*np.dot(WEIGHTS,fun(u))/2


def watson(damping):
    def core(u):
        return (np.i0(u)*np.exp(-u))**3*np.exp(-damping*u)
    def tail(v):
        # u=1/v^2, expansion of sqrt(2*pi*u) exp(-u) I0(u).
        scale=np.ones_like(v)
        term=np.ones_like(v)
        for m in range(1,14):
            term*=v*v*((2*m-1)**2/(8*m))
            scale+=term
        return 2*(scale/math.sqrt(2*math.pi))**3*np.exp(-damping/(v*v))
    vmax=1/math.sqrt(50)
    breaks=sorted({0.,vmax,*[x for c in (.25,1.,4.) if 0<(x:=c*math.sqrt(damping))<vmax]})
    return sum(integrate(core,a,b) for a,b in ((0.,1.),(1.,10.),(10.,50.)))+sum(integrate(tail,a,b) for a,b in zip(breaks,breaks[1:]))


def root(fun,a,b):
    lo=fun(a)
    assert lo*fun(b)<0
    for _ in range(54):
        x=(a+b)/2
        if lo*fun(x)>0:
            a=x
        else:
            b=x
    return (a+b)/2


def calculate():
    gconst=watson(0)
    assert math.isclose(3*gconst,1.516386059151978,abs_tol=3e-13)
    ans={}
    for name in ("hard","separate","harmonic"):
        h,b=transferred_block(name)
        outer=np.outer(b,b)
        def ground_edge(j):
            return np.linalg.eigvalsh(h-gconst/(4*j)*outer)[0]+12*j
        jcrit=root(ground_edge,.07,.16)
        def values(j):
            bottom=-12*j
            s=b@np.linalg.solve(bottom*np.eye(len(b))-h,b)
            scattering=s/(1+gconst*s/(4*j))/(8*math.pi*j)
            out={"J":j,"length_over_spacing":float(scattering),"lowest_crossing_witness":float(ground_edge(j))}
            if ground_edge(j)<0:
                def pole(gap):
                    g=-watson(gap/(4*j))/(4*j)
                    return np.linalg.eigvalsh(h+g*outer)[0]+gap-bottom
                gap=root(pole,0.,2.)
                out.update(binding=float(gap),continuum_length_binding_ratio=gap*scattering**2/(2*j))
            return out
        ans[name]={"first_resonant_J":jcrit,"checks":[values(j) for j in (.09,.0944,.1,jcrit-.0001)]}
    return {"three_times_scaled_heat_kernel_integral":float(3*gconst),"layouts":ans}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:check(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):check(x,y)
    else:
        assert math.isclose(a,b,rel_tol=1e-8,abs_tol=5e-12),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check",action="store_true")
    modes.add_argument("--write",action="store_true")
    args=p.parse_args()
    r=calculate()
    dest=HERE/"independent_results.json"
    if args.write:
        dest.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
    else:
        check(r,json.loads(dest.read_bytes()))
        print("2943 cubic heat kernel, crossing uniqueness and shallow binding independently verified.")
