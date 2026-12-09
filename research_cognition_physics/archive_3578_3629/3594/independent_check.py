"""Analytic Fourier curl of a single elementary oriented face and its thermal characteristic."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
TEMPERATURES=[0,.25,.5,1.,2.,4.]
TARGET_TAIL=1e-8


def calculate():
    inp=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    geom=json.loads((HERE/inp["lengths_from"]).read_text(encoding="utf-8"))
    assert inp["xy_loop_signed_axes"]==[1,2,-1,-2] and inp["yz_loop_signed_axes"]==[2,3,-2,-3]
    r=geom["equilibrium_bond"]*np.array(geom["axis_stretches"])
    gamma=r*np.exp((1-r*r)/2)
    q=inp["unit_charge"]
    ux=2*inp["single_x_hop_work"]/q**2
    electric=ux*(gamma[0]/gamma)**2
    lengths=np.array(inp["cells"])
    vol=np.prod(lengths)
    frequencies=[]; diff_strength=[]; works=[[],[]]
    tune=2*np.pi*np.array(inp["quarter_period_winding"])/lengths
    delay=np.pi/(4*np.linalg.norm(gamma*np.sin(tune/2)))
    for idx in np.ndindex(*lengths):
        if not any(idx):
            continue
        k=2*np.pi*np.array(idx)/lengths
        s=np.sin(k/2)
        b=2*gamma*s
        w=np.linalg.norm(b)
        # Entire loop is the lattice curl of one filled plaquette.
        pref=2j/np.sqrt(vol)
        x=pref*np.exp(-.5j*(k[0]+k[1]))*np.array([s[1],-s[0],0])
        y=pref*np.exp(-.5j*(k[1]+k[2]))*np.array([0,s[2],-s[1]])
        moment=q*np.sqrt(electric)
        p1,p2=moment*x,moment*y
        assert max(abs(np.dot(b,p1)),abs(np.dot(b,p2)))<1e-13
        diff_strength.append(4*np.sin(w*delay/2)**2*np.vdot(p1-p2,p1-p2).real/(2*w))
        for n,(first,last) in enumerate([(p1,p2),(p2,p1)]):
            tot=first*np.exp(-1j*w*delay)+last
            works[n].append(np.vdot(tot,tot).real/2)
        frequencies.append(w)
    w=np.array(frequencies)
    d=np.array(diff_strength)
    rows=[]
    for temperature in TEMPERATURES:
        if temperature:
            nbar=1/np.expm1(w/temperature)
            floor=0
            def excluded(max_n):
                # Two independent polarizations per nonzero k. Product Gibbs law.
                log_p=2*np.log1p(-np.exp(-(max_n+1)*w/temperature)).sum()
                return -np.expm1(log_p)
            while excluded(floor)>TARGET_TAIL:
                floor+=1
            error=excluded(floor)
        else:
            nbar=np.zeros_like(w)
            floor=0
            error=0.
        char=np.exp(-.5*np.dot(d,2*nbar+1))
        root_fidelity=np.exp(-.5*np.dot(d,1/(2*nbar+1)))
        rows.append(dict(temperature=temperature,visibility=char,Uhlmann_fidelity_squared_convention=root_fidelity**2,
                         root_fidelity=root_fidelity,thermal_energy_above_vacuum=2*np.dot(w,nbar),
                         thermal_quanta=2*nbar.sum(),initial_per_mode_cap=floor,tail=error))
    assert abs(rows[0]["visibility"]-.10217433)<1e-8
    assert abs(sum(works[0])-sum(works[1]))<1e-11
    return dict(temperatures=rows,nonzero_wavevectors=len(w),polarizations=2,delay=delay,omega_min=min(w),
                work_xy_then_yz=sum(works[0]),work_yz_then_xy=sum(works[1]))


def clean(obj):
    if isinstance(obj,dict):
        return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [clean(v) for v in obj]
    return float("%.12g"%obj) if isinstance(obj,(float,np.floating)) else obj


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return abs(a-b)<1e-10*(1+abs(a))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=clean(calculate())
    target=HERE/"independent_results.json"
    if args.check:
        assert compare(data,json.loads(target.read_text(encoding="utf-8")))
        print("3594 independent check passed")
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
