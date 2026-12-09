"""Two independent conditional offsets on the actual compact yz integer-exchange sector."""
import argparse
from itertools import product
import json
from math import isclose, pi
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def graph(cfg,material,cap):
    n=cfg["x_sites"]
    states=[(*s,-sum(s)) for s in product(range(-cap,cap+1),repeat=n-1) if abs(sum(s))<=cap]
    e=np.asarray(states)
    index={s:i for i,s in enumerate(states)}
    links=[]
    j=material["K1_single_curl"]*material["single_cosine_weight"]
    j2=material["K2_double_curl"]*material["double_cosine_weights_xx_yy_zz_xy_xz_yz"][-1]
    for r in range(n):
        one=np.eye(n,dtype=int)[r]
        d=np.roll(one,-1)-one
        dd=np.roll(d,-1)-d
        for kind,(step,amp) in enumerate(((d,j),(-d,j),(-dd,j2))):
            dest=np.array([index.get(tuple(row),-1) for row in e+step])
            ix=np.flatnonzero(dest>=0)
            links.append((r,kind,step,amp,ix,dest[ix]))
    onsite=material["U_tensor_electric"]*np.sum(e**2,axis=1)
    return e,onsite,links


def ham(sector,chosen,a,b,gauge=None):
    states,diag,links=sector
    h=np.diag(diag.astype(complex))
    for r,kind,step,amp,i,j in links:
        eta=0.
        if kind==0 and r in chosen:
            eta=a if r==chosen[0] else b
        if gauge is not None:
            eta+=gauge@step
        h[j,i]-=amp*np.exp(1j*eta)/2
        h[i,j]-=amp*np.exp(-1j*eta)/2
    return h


def free(e,beta):
    return float(e[0]-np.log(np.exp(-beta*(e-e[0])).sum())/beta)


def ramsey(ref,alt,beta,time):
    e,u=ref; d,v=alt
    p=np.exp(-beta*(e-e[0]));p/=sum(p)
    overlap=abs(u.conj().T@v)**2
    return (p*np.exp(1j*e*time)) @ overlap @ np.exp(-1j*d*time)


def measure(cfg,mat,cap):
    sec=graph(cfg,mat,cap)
    loc=cfg["biased_gate_sites"]
    angle=cfg["phase_per_bit"]
    e0,u0=np.linalg.eigh(ham(sec,loc,0,0))
    low=(e0,u0)
    one=np.linalg.eigh(ham(sec,loc,angle,0))
    unit=mat["K1_single_curl"]*mat["single_cosine_weight"]
    out={}
    for sign in (-1,1):
        two=np.linalg.eigh(ham(sec,loc,angle,sign*angle))
        solo=np.linalg.eigh(ham(sec,loc,0,sign*angle))
        assert np.allclose(one[0],solo[0])
        rows={}
        for beta in cfg["inverse_temperatures"]:
            values=[free(e,beta) for e in (e0,one[0],solo[0],two[0])]
            single=values[1]-values[0]
            both=values[3]-values[0]
            assert 0<=single<=unit*angle**2/2 and 0<=both<=unit*angle**2
            rows[str(beta)]={"one_bit_cost":single,"two_bit_cost":both,
                             "connected_free_energy":both-2*single}
        ground=two[0][0]-one[0][0]-solo[0][0]+low[0][0]
        beta=cfg["inverse_temperatures"][0]
        t=cfg["sudden_ramsey_time"]
        l0,l1=ramsey(low,solo,beta,t),ramsey(one,two,beta,t)
        out[str(sign)]={"ground_connected_energy":float(ground),"thermal":rows,
                        "sudden_ramsey_visibility_by_first_bit":[float(abs(l0)),float(abs(l1))],
                        "sudden_ramsey_relative_phase":float(np.angle(l1*l0.conjugate()))}
    phi=np.linalg.eigvalsh(ham(sec,loc,pi,0))
    beta=cfg["inverse_temperatures"][0]
    unfrustrate=free(e0,beta)-free(phi,beta)
    assert unfrustrate<0
    weak=cfg["small_phase_per_bit"]
    weak_single=free(np.linalg.eigvalsh(ham(sec,loc,weak,0.)),beta)
    weak_cost={str(s):free(np.linalg.eigvalsh(ham(sec,loc,weak,s*weak)),beta)-2*weak_single+free(e0,beta)
               for s in (-1,1)}
    assert weak_cost["1"]>0>weak_cost["-1"]
    gauge=np.array([0.25,-0.14,0.42,0.08])
    phases=np.exp(1j*sec[0]@gauge)
    bare=ham(sec,loc,angle,0.)
    assert np.max(abs(ham(sec,loc,angle,0.,gauge)-phases[:,None]*bare*phases.conj()[None,:]))<1e-13
    return {"dimension":len(e0),"bias_sign":out,"free_energy_change_removing_pi_defect":unfrustrate,
            "small_phase_connected_energy_by_sign":weak_cost}


def floats(data):
    if isinstance(data,dict):
        for k,row in data.items():
            if k!="dimension":
                yield from floats(row)
    elif isinstance(data,list):
        yield from data
    else:
        yield data


def calc():
    cfg=read("independent_inputs.json")
    mat=read(cfg["tensor_material"])
    small,large=[measure(cfg,mat,n) for n in cfg["integer_cutoffs"]]
    assert max(abs(a-b) for a,b in zip(floats(small),floats(large)))<2e-5
    return large


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(close(v,w) for v,w in zip(a,b))
    return isclose(a,b,rel_tol=4e-7,abs_tol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calc()
    if args.check:
        assert close(result,read("independent_results.json"))
        print("3300 compact real exchange graph, two-bit free energies, Ramsey and frustration controls verified")
    else:
        (HERE/"independent_results.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
