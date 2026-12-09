"""Propagate the modulus amplitudes from a regular future horizon to the far zone."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def points(x):
    # y=log(r-1) solves y+exp(y)=x-1; avoids a near-horizon subtraction.
    y=np.where(x<=2,x-1,np.log(np.maximum(1.,x)))
    for _ in range(9):
        exp_y=np.exp(y)
        y-=(y+exp_y-(x-1))/(1+exp_y)
    shift=np.exp(y)
    r=1+shift
    return r,shift/r**4


def solve(freqs,window):
    left,right,h=window
    count=round((right-left)/h)
    x=np.linspace(left,right,2*count+1)
    r,V=points(x)
    h=(right-left)/count
    w=np.array(freqs,dtype=float)
    u=np.exp(-1j*w*left)
    v=-1j*w*u
    for j in range(count):
        c1=V[2*j]-w*w
        c2=V[2*j+1]-w*w
        c4=V[2*j+2]-w*w
        a=c1*u
        v2=v+h*a/2
        b=c2*(u+h*v/2)
        v3=v+h*b/2
        c=c2*(u+h*v2/2)
        v4=v+h*c
        d=c4*(u+h*v3)
        u,v=u+h*(v+2*v2+2*v3+v4)/6,v+h*(a+2*b+2*c+d)/6
    inc=(u-v/(1j*w))*np.exp(1j*w*right)/2
    out=(u+v/(1j*w))*np.exp(-1j*w*right)/2
    transmission=1/abs(inc)**2
    refl=abs(out/inc)**2
    flux=1-transmission-refl
    assert np.max(abs(flux))<2e-7
    # Discarded absolute area of the nonnegative potential at each end.
    return [{"omega_rh":freq,"transmission":float(t),"reflection":float(s),
             "s_wave_absorption_over_area":float(t/(4*freq**2)),
             "flux_residual":float(f),
             "omitted_left_potential_integral_over_omega":(1-r[0]**-2)/(2*freq),
             "omitted_right_potential_integral_over_omega":r[-1]**-2/(2*freq)}
            for freq,t,s,f in zip(freqs,transmission,refl,flux)]


def calculate(cfg):
    rows=[solve(cfg["omega_rh"],v) for v in cfg["windows"]]
    for a,b in zip(*rows):
        assert abs(a["transmission"]/b["transmission"]-1)<5e-5
    return {"two_cutoffs":rows,"finite_to_quasistatic_ratio":rows[-1][-1]["s_wave_absorption_over_area"]}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-7,abs_tol=1e-11)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    data=calculate(json.loads((HERE/"independent_inputs.json").read_bytes()))
    output=HERE/"independent_results.json"
    if ap.parse_args().check:
        assert same(data,json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("3328 modulus transmission, flux balance and finite-frequency area comparison verified")
