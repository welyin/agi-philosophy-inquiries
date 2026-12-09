"""Two valleys of the full lattice, flux scattering and pulse timing in a reference arm."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent
CENTER,WIDTH=.2,.045
ALPHA=np.pi/2


def scatter(n,valley,transverse,alpha,e):
    """e=E*b; transmission relative to an equal free path, k times b returned."""
    mass=-valley*transverse
    if n:
        a=1-valley*np.sin(transverse/n)
        en=e/n
        kz=2*np.arcsin(np.sqrt((en**2-(a-1)**2)/(4*a)))
        prop=en-alpha/n
        matrix=np.array([[a*a-prop**2,-prop],[prop,1.]])/a
        layer=np.linalg.matrix_power(matrix,n)
        y=((a-1)+a*np.expm1(-1j*kz))/en
        phase=n*kz
    else:
        phase=np.sqrt(e**2-mass**2)
        y=(mass-1j*phase)/e
        prop=e-alpha
        q=np.sqrt(complex(prop**2-mass**2))
        generator=np.array([[mass,-prop],[prop,-mass]])
        layer=np.cos(q)*np.eye(2)+np.sinc(q/np.pi)*generator
    lead=np.array([[1.,1.],[y,np.conj(y)]])
    transfer=np.linalg.solve(lead,layer@lead)
    amp=np.exp(-1j*phase)/transfer[1,1]
    refl=-transfer[1,0]/transfer[1,1]
    assert abs(abs(amp)**2+abs(refl)**2-1)<1e-11
    return amp,phase


def read(n,valley,q,alpha,nquad=64):
    z,weight=leggauss(nquad)
    scaled=CENTER+WIDTH*z
    p=weight*np.cos(np.pi*z/2)**4
    p/=p.sum()
    def get(en):
        result=[scatter(n,valley,q,alpha,e) for e in en]
        return np.array([x[0] for x in result]),np.array([x[1] for x in result])
    t,phase=get(scaled)
    step=2e-6
    tp,pp=get(scaled+step)
    tm,mp=get(scaled-step)
    transmission=float(p@abs(t)**2)
    relative_delay=np.imag((tp-tm)/(2*step*t))
    free_time=(pp-mp)/(2*step)
    trans_weight=p*abs(t)**2/transmission
    overlap=p@t
    ports=[.25*(1+transmission+2*np.real(overlap*np.exp(1j*theta))) for theta in (0,np.pi/2,-np.pi/2)]
    assert max(abs(ports[1]+ports[2]+(1-transmission)/2-1),0)<1e-12
    return dict(transmitted=transmission,interference_Re=overlap.real,interference_Im=overlap.imag,
                detector_0_plus90_minus90=ports,mean_free_time_in_b= p@free_time,
                mean_gate_time_in_b=trans_weight@(free_time+relative_delay),
                excess_time_in_b=trans_weight@(free_time+relative_delay)-p@free_time,
                mean_transmitted_e=trans_weight@scaled)


def calc():
    normal={str(n):{str(s):read(n,1,0,s*ALPHA) for s in [-1,1]} for n in [0,8,32]}
    oblique={}
    for n in [0,8,32,128]:
        oblique[str(n)]={str(v):read(n,v,.12,ALPHA) for v in [-1,1]}
    test=read(32,1,.12,ALPHA,100)
    orig=oblique["32"]["1"]
    err=max(abs(test[key]-orig[key]) for key in ["transmitted","interference_Re","excess_time_in_b"])
    assert err<5e-9
    for k in [-1,1]:
        free=read(32,k,.12,0)
        assert abs(free["transmitted"]-1)<1e-12 and abs(free["excess_time_in_b"])<1e-8
    return dict(inputs=dict(e0=CENTER,e_halfwidth=WIDTH,alpha=ALPHA,scaled_oblique_kx=.12,
                            valley_centers=[-np.pi/2,np.pi/2],n_zero_means="continuum"),
                normal=normal,oblique=oblique,quadrature_change=err)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,abs_tol=3e-8,rel_tol=1e-6),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=calc()
    dest=HERE/"independent_results.json"
    if args.check:
        compare(out,json.loads(dest.read_text(encoding="utf-8")))
        print("3369 finite lattice, valley, reference ports and delay checks passed")
    else:
        dest.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
