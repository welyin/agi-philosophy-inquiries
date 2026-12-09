"""Cut-space certificate and the flux cost of a specified site-dependent rotation."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def step(p,d,t,L):
    return tuple((v+(t if d==i else 0))%L for i,v in enumerate(p))


def support_certificate(L):
    origin=(0,0,0)
    emitters={origin,*(step(origin,i,-1,L) for i in range(3))}
    seed=(2,2,2)
    visited={seed}
    work=[seed]
    while work:
        p=work.pop()
        for d,t in itertools.product(range(3),(-1,1)):
            q=step(p,d,t,L)
            emitter=p if t==1 else q
            if emitter not in emitters and q not in visited:
                work.append(q)
                visited.add(q)
    assert len(visited)==L**3-1 and origin not in visited
    for d in range(3):
        assert all(step(seed,d,t,L) not in emitters for t in range(L))
    return {"component_sizes":[1,len(visited)],"untouched_primitive_windings":3}


def divergence(E):
    return sum(E[i]-np.roll(E[i],1,axis=i) for i in range(3))


def pattern(L,slab):
    r=np.indices((L,L,L))
    V=L**3
    sx=(-1.)**(r[1]+r[2])/math.sqrt(V)
    sy=(-1.)**(r[0]+r[2])/math.sqrt(V)
    parity=(-1.)**r.sum(axis=0)/math.sqrt(V)
    rotate=np.ones_like(sx,dtype=bool) if slab is None else r[slab]%2==1
    E=np.array([np.where(rotate,0.,sx),np.where(rotate,sy,0.),np.zeros_like(sx)])
    charge=divergence(E)
    axes=2*np.pi*np.fft.fftfreq(L)
    freq=np.array(np.meshgrid(axes,axes,axes,indexing="ij"))
    D=1-np.exp(-1j*freq)
    lap=np.sum(abs(D)**2,axis=0)
    rho=np.fft.fftn(charge,norm="ortho")
    phi=np.divide(rho,lap,out=np.zeros_like(rho),where=lap>1e-14)
    EL=np.fft.ifftn(D.conj()*phi,axes=(1,2,3),norm="ortho").real
    T=E-EL
    assert np.max(abs(divergence(T)))<5e-14
    assert np.max(abs(E.mean(axis=(1,2,3))))<4e-15
    longitudinal=float(np.sum(EL**2))
    return {"checkerboard_charge":float(np.sum(parity*charge)),
            "charge_l1_in_input_flux_units":float(abs(charge).sum()),
            "minimum_relative_electric_squared_error":longitudinal,
            "closest_neutral_amplitude_norm":math.sqrt(1-longitudinal)}


def calculate():
    cfg=read(HERE/"inputs.json")
    dev=read(HERE/cfg["network"])
    rows=[]
    for L in [dev["cells_per_axis"],cfg["also_check_size"]]:
        probes=[pattern(L,axis) for axis in (None,0,2)]
        assert abs(probes[1]["checkerboard_charge"]-1)<1e-12
        assert abs(probes[1]["minimum_relative_electric_squared_error"]-1/12)<1e-13
        assert probes[0]["charge_l1_in_input_flux_units"]==probes[2]["charge_l1_in_input_flux_units"]==0.
        rows.append({"L":L,"connectivity":support_certificate(L),
                     "fixed_flux_transverse_modes":2*(L**3-1),
                     "maximum_independently_faithful_SU3_factors_on_one_quantum":2*(L**3-1)//3,
                     "uniform_xslab_zslab":probes})
    return {"round":3704,"rows":rows}


def verify(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            verify(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            verify(a,b)
    else:
        assert math.isclose(x,y,rel_tol=2e-11,abs_tol=1e-14),(x,y)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result=calculate()
    if p.parse_args().check:
        verify(result,read(HERE/"results.json"))
        print("3704 localized cut space and staggered electric-charge tests passed")
    else:
        print(json.dumps(result,indent=2))
