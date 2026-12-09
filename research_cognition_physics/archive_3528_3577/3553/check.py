"""Finite positive comparison network and its continuum Schur response."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def continuum(k, B, g, S, c, v):
    lo, hi = 0., (c*c-v*v)*k*k
    for _ in range(78):
        y = (lo+hi)/2
        rhs = y*(B+g*g*(S-y*math.log1p(S/y)))
        if rhs < B*(c*c-v*v)*k*k:
            lo=y
        else:
            hi=y
    y=(lo+hi)/2
    beta = B+g*g*(S-2*y*math.log1p(S/y)+y*S/(S+y))
    read = g*(S*S/2-y*S+y*y*math.log1p(S/y))
    omega=math.sqrt(c*c*k*k-y)
    relative=read-g*S*S/2
    return dict(omega=omega, distance_squared_to_edge=y,
                group_speed=k*(c*c+(v*v-c*c)*B/beta)/omega,
                relative_to_bare_port_amplitude=relative/read,
                relative_port_static_pole=relative**2/(beta*omega**2),
                record_fraction=B/beta, stress_oscillator_fraction=read**2/(beta*S**3/3))


def assembled(n,k,B,g,S,c,v):
    ds=S/n
    s=(np.arange(n)+.5)*ds
    h=np.sqrt(ds)*s
    V=np.diag(s+c*c*k*k)
    if B:
        mat=np.zeros((n+1,n+1))
        mat[1:,1:]=V
        mat[0,0]=v*v*k*k+g*g*np.sum(s)*ds/B
        mat[0,1:]=mat[1:,0]=-g*h/math.sqrt(B)
        port=np.r_[0.,h]
    else:
        # Stationary comparator of zero inertia; eliminate R from the positive squares.
        mat=V-np.outer(h,h)/(ds*np.sum(s))
        port=h
    eigen, modes=np.linalg.eigh(mat)
    projection=modes[:,0]
    ref=float(projection[0]**2) if B else 0.
    frac=float(abs(projection@port)**2/(port@port))
    assert eigen[0]>-1e-13
    if not B:
        assert abs(eigen[0]-c*c*k*k)<1e-12 and abs(frac-.75)<1/n**2
    return dict(omega=math.sqrt(max(0.,float(eigen[0]))), record_fraction=ref,
                stress_oscillator_fraction=frac)


def compute():
    cfg=json.loads((HERE/'inputs.json').read_bytes())
    S,g=cfg['spectral_upper'],cfg['comparison_gain']
    B,c,v=cfg['record_inertia'],cfg['bath_speed'],cfg['record_speed']
    ref=B/(B+g*g*S)
    speed=math.sqrt((1-ref)*c*c+ref*v*v)
    rows=[]
    for k in cfg['wave_numbers']:
        exact=continuum(k,B,g,S,c,v)
        dk=1e-5
        numer=(continuum(k+dk,B,g,S,c,v)['omega']-continuum(k-dk,B,g,S,c,v)['omega'])/(2*dk)
        assert abs(exact['group_speed']-numer)<1e-8
        groups=[assembled(n,k,B,g,S,c,v) for n in cfg['bins']]
        for key in exact:
            if key in groups[-1]:
                assert abs(exact[key]-groups[-1][key])<6e-4
        rows.append(dict(k=k,continuum=exact,finite_bins=groups))
    common=assembled(cfg['bins'][-1],0,B,g,S,c,v)
    assert abs(common['record_fraction']-ref)<1e-12
    assert abs(common['stress_oscillator_fraction']-.75*(1-ref))<1e-5
    no_mass=assembled(cfg['bins'][-1],cfg['finite_response_k'],0,g,S,c,v)
    return dict(soft_speed=speed, record_fraction_soft=ref,
                stress_fraction_soft=.75*(1-ref), rows=rows, no_inertia=no_mass)


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: verify(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): verify(a,b)
    else: assert math.isclose(x,y,rel_tol=1e-8,abs_tol=3e-8)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    out=compute()
    path=HERE/'results.json'
    if parser.parse_args().check:
        verify(out,json.loads(path.read_bytes()))
        print('3553 positive comparison, record and stress residues verified')
    else:
        with path.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(out,indent=2)+'\n')
