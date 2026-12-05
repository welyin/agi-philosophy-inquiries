"""Centered transverse flux autocorrelation on bounded integer links."""
import argparse
from decimal import Decimal as D, localcontext
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def cell():
    sites=list(product(range(2),repeat=3))
    by={t:i for i,t in enumerate(sites)}
    def step(t,a):
        return tuple(v+(j==a) for j,v in enumerate(t))
    edges=[(x,step(x,a),a) for x in sites for a in range(3) if not x[a]]
    lookup={(x,a):i for i,(x,_,a) in enumerate(edges)}
    incidence=np.zeros((8,12),dtype=int)
    for i,(u,v,_) in enumerate(edges):
        incidence[by[u],i]=1;incidence[by[v],i]=-1
    faces=[]
    for a in range(3):
        for b in range(a+1,3):
            for x in sites:
                if x[a] or x[b]:
                    continue
                f=np.zeros(12,dtype=int)
                for k,sgn in [((x,a),1),((step(x,a),b),1),((step(x,b),a),-1),((x,b),-1)]:
                    f[lookup[k]]=sgn
                assert not np.any(incidence@f)
                faces.append((a,b,f))
    # A spanning tree; the five chord currents determine all seven tree edges.
    root=(0,0,0);tree=[]
    for x in sites:
        if x==root:
            continue
        a=next(j for j in range(3) if x[j])
        parent=tuple(v-(j==a) for j,v in enumerate(x))
        tree.append(lookup[parent,a])
    chord=sorted(set(range(12))-set(tree))
    wanted=incidence[:,lookup[root,0]]
    inverse=np.rint(np.linalg.inv(incidence[1:,tree])).astype(int)
    assert np.array_equal(inverse@incidence[1:,tree],np.eye(7,dtype=int))
    states=[]
    for values in product((-1,0,1),repeat=5):
        n=np.zeros(12,dtype=int)
        n[chord]=values
        n[tree]=inverse@(wanted[1:]-incidence[1:,chord]@n[chord])
        assert np.array_equal(incidence@n,wanted)
        if max(abs(n))<=1:
            states.append(n)
    return edges,faces,np.array(states)


def cube_test(temp,times):
    edges,faces,states=cell()
    code={tuple(x):j for j,x in enumerate(states)}
    energy=np.sum(states**2,axis=1)/2
    prob=np.exp(-energy/temp);prob/=prob.sum()
    gen=np.zeros((len(prob),len(prob)))
    activity=0.
    moves=0
    for i,x in enumerate(states):
        for a,b,f in faces:
            for sign in (1,-1):
                j=code.get(tuple(x+sign*f))
                if j is None:
                    continue
                rate=min(1.,math.exp((energy[i]-energy[j])/temp))
                gen[i,j]+=rate
                moves+=1
                if (a,b)==(0,1):
                    activity+=prob[i]*rate
    np.fill_diagonal(gen,-gen.sum(axis=1))
    selfadjoint=prob[:,None]**.5*gen/prob[None,:]**.5
    assert np.max(abs(selfadjoint-selfadjoint.T))<1e-12
    rates,states_spectral=np.linalg.eigh(-selfadjoint)
    assert sum(abs(rates)<1e-10)==1
    f=states@np.array([(-1)**x[0] if a==1 else 0 for x,_,a in edges])
    f=f-f@prob
    coeff=(states_spectral.T@(prob**.5*f))**2
    var=float(coeff.sum()); slope=float(rates@coeff)
    assert abs(slope-2*activity)<1e-10
    corr={}
    for t in times:
        actual=float(coeff@np.exp(-np.maximum(0,rates)*t)/var)
        floor=math.exp(-slope*t/var)
        assert floor<=actual+1e-11
        corr[str(t)]={"normalized":actual,"Jensen":floor}
    return {"states":len(prob),"allowed_directed_jumps":moves,"mean_XY_face_moves_per_time":activity,
            "connected_components":1,"variance":var,"minus_initial_slope":slope,
            "supported_spectral_rates_over_tolerance":[float(rate) for rate,c in zip(rates,coeff) if c>1e-9],
            "C_over_C0":corr}


def timed_odd(temp,time):
    # Uniformization with positive transition probabilities and a certified Poisson tail.
    with localcontext() as c:
        c.prec=55
        b=(-D(2)/D(temp)).exp()
        p=[b/(1+2*b),1/(1+2*b),b/(1+2*b)]
        z=[-1,0,1,1,0,-1]
        stationary=[p[zz+1]/2 for zz in z]
        traffic=p[0]
        jump=[traffic/pi for pi in stationary]
        assert max(jump)==2
        for i in range(6):
            j=(i+1)%6
            # The reverse of i -> j is Theta(j) -> Theta(i).
            assert (5-j+1)%6==5-i
            assert abs(stationary[i]*jump[i]-stationary[5-j]*jump[5-j])<D("1e-52")
        for before in (-1,0,1):
            for after in (-1,0,1):
                if abs(after-before)==1:
                    seen=sum(stationary[i]*jump[i] for i in range(6)
                             if z[i]==before and z[(i+1)%6]==after)
                    assert abs(seen-min(p[before+1],p[after+1]))<D("1e-52")
        v=list(map(D,z))
        rate=max(jump);a=rate*D(str(time))
        weight=(-a).exp();raw=D(0)
        N=60
        for k in range(N+1):
            raw+=weight*sum(pi*zz*q for pi,zz,q in zip(stationary,z,v))
            v=[(1-j/rate)*v[i]+(j/rate)*v[(i+1)%6] for i,j in enumerate(jump)]
            weight*=a/D(k+1)
        remainder=weight/(1-a/D(N+2))
        var=2*p[0]
        ordinary=( -D(str(time)) ).exp()  # Lz=-z for the ordinary detailed-balance comparator.
        assert raw+remainder < 0 and remainder<D("1e-35")
        half_width=abs(raw)/2
        n=math.ceil(2*math.log(40)/float(half_width)**2)
        return {"states":6,"one_face_pi":[float(k) for k in p],
                "completed_move_rate":float(4*traffic),"raw_variance":float(var),
                "ordinary_C_over_C0":float(ordinary),"odd_C_over_C0":float(raw/var),
                "odd_raw_C":float(raw),"poisson_tail_raw_ub":str(float(remainder)),
                "CT_clock_rate_uniformization":2,"observation_time":time,
                "unselected_batches_sufficient_half_raw_margin_95pct":n,
                "one_time_direction_events_match":True}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,float):
        return round(x,9)
    return x


def run():
    p=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    old=json.loads((HERE/p["thermal"]).read_text(encoding="utf-8"))
    assert p["temperature_over_K"]==old["k_B_T_over_link_stiffness"]
    assert p["registered_source_separation"] in old["distances_one_step_along_axis"]
    assert (HERE/p["charge"]).is_file() and (HERE/p["source"]).is_file()
    return clean({"units":"K=1, completed attempted Metropolis rate per signed face=1",
                  "full_parent_side":old["side"],"full_parent_edge_cap":old["finite_edge_limit"],
                  "cube":cube_test(p["temperature_over_K"],p["times"]),
                  "target_same_temperature_local_face":timed_odd(p["temperature_over_K"],p["test_time"])})


def main():
    cli=argparse.ArgumentParser();cli.add_argument("--check",action="store_true")
    opts=cli.parse_args();val=run()
    dest=HERE/"results.json"
    raw=(json.dumps(val,indent=2,sort_keys=True)+"\n").encode()
    if opts.check:
        assert json.loads(dest.read_text(encoding="utf-8"))==val
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
