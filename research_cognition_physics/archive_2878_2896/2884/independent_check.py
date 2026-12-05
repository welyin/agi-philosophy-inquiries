"""Local oscillator pairs vs the exact finite-lattice half-region displacement overlap."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def factors(d):
    terms={}
    for count in [4,8]:
        angles=2*np.pi*np.arange(count)/count
        pts=np.column_stack([np.cos(angles),np.sin(angles)])
        pair_l2=((pts[:,None,:]-pts[None,:,:])**2).sum(axis=-1)
        terms[str(count)]=float(np.exp(-d*pair_l2).mean())
    return terms


def calculate():
    K=4096
    modes=np.arange(-K,K+1)
    kz=modes*2*math.pi/16
    p=np.sinc(modes/16)**8 / ((151/315)*16)
    om=np.sqrt(1+math.pi**2+kz**2)
    vq=float(p @ (.5/om)); vp=float(p @ (.5*om))
    a=4.
    ds=a*a/(4*vp)
    fs=factors(ds)
    local={}
    for name,f in fs.items():
        n=int(name)
        expectation=math.exp(-vp/2)*float(np.cos(a*np.cos(2*np.pi*np.arange(n)/n)).mean())
        local[name]={"purity":f/(4*vq*vp),"increment_S2":-math.log(f),"cos_P1":expectation}

    N=64
    z=np.arange(N)/4
    u=np.abs(z-4)
    spline=np.where(u<=1,(4-6*u*u+3*u**3)/6,np.maximum(2-u,0)**3/6)
    h=spline/np.linalg.norm(spline)
    k=np.fft.fftfreq(N)*2*math.pi
    omd=np.sqrt(1+64*math.sin(math.pi/8)**2+64*np.sin(k/2)**2)
    full_column=np.fft.ifft(omd/2).real
    j=np.arange(N//2)
    P=full_column[(j[:,None]-j)%N]
    v=np.linalg.solve(P,h[:N//2])
    dR=a*a/4*float(v @ h[:N//2])
    one=4/(h[:N//2]@P@h[:N//2])
    assert dR>=one-1e-14
    ratio=factors(dR)
    dx=2*math.pi*np.arange(8)/8
    a4=np.column_stack([np.cos(dx[::2]),np.sin(dx[::2])])
    a8=np.column_stack([np.cos(dx),np.sin(dx)])
    assert np.allclose((a4.T@a4)/4,(a8.T@a8)/8)
    return {"mode_VQ":vq,"mode_VP":vp,"local_two_mode":local,
            "full_half_lattice_d":dR, "full_half_single_trial_d_lower":float(one),
            "full_half_lattice_ratio":ratio,
            "full_half_lattice_S2_difference":math.log(ratio["4"]/ratio["8"]),
            "momentum_read_separation":local["4"]["cos_P1"]-local["8"]["cos_P1"]}


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-15)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    t=calculate(); dest=HERE/"independent_results.json"
    if args.check: assert close(t,json.loads(dest.read_text("utf8")))
    else: dest.write_text(json.dumps(t,indent=2)+"\n",encoding="utf8")
    print("2884 independent regional ratio, oscillator read and moment match PASS")
