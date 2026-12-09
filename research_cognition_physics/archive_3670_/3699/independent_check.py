"""Permutation orbits, characteristic roots, and finite differences of total free energy."""
import argparse
import collections
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def calculate():
    cfg=read(HERE/"inputs.json")
    dev=read(HERE/cfg["instrument"])
    src=read(HERE/cfg["source"])
    lam=dev["lambda"]
    f0=dev["f0_Hz"]
    h=dev["Planck_Js"]
    kb=dev["Boltzmann_J_per_K"]
    length=dev["length_unit_m"]
    tc,th=dev["temperatures_K"]
    xcal=dev["symmetric_displacement_m"]/length
    df=dev["frequency_halfwidth_Hz"]
    tgate=1/(4*src["swap_rate_Hz"])
    t1=src["common_population_lifetime_s"]
    r=src["force_gate_after_swap_s"]/t1
    keep=math.exp(-tgate/t1)*(-math.expm1(-r))/r
    cargo_gain=-1e18*h*f0*math.sqrt(8*(1+4*lam))*4*lam/(1+4*lam)*keep/length

    def value(n,gamma=0,mixed=0,selector=None):
        axis=4*np.sin(np.pi*np.arange(n//2+1)/n)**2
        count=collections.Counter(tuple(sorted(min(m,n-m) for m in a))
                                  for a in itertools.product(range(n),repeat=3))
        del count[(0,0,0)]
        shells=np.array(list(count))
        w=np.array(list(count.values()))
        v=axis[shells]
        assert w.sum()==n**3-1
        poly=(v-1)*(v-3)*(v-4)
        extra=v.prod(axis=1)*np.square(poly).sum(axis=1)/64
        if n==6:
            assert max(extra)<1e-26
        g=1+gamma*poly+mixed*extra[:,None]
        if selector is not None:
            g=(shells==selector).astype(float)
        total=v.sum(axis=1)
        def free(x):
            mag=1+lam*v*(1+x*g)**2
            tr=((total[:,None]-v)*mag).sum(axis=1)
            det=total*(v*np.roll(mag,1,axis=1)*np.roll(mag,-1,axis=1)).sum(axis=1)
            split=np.sqrt(np.maximum(0.,tr*tr-4*det))
            high=(tr+split)/2
            f=f0*np.sqrt(np.column_stack((det/high,high)))
            r4=1. if selector is None else float(selector==n//2)
            fc=f0*math.sqrt(8*(1+4*lam*(1+x*r4)**2))
            def thermal(ff):
                z=-np.expm1(-h*ff/(kb*th))
                y=-np.expm1(-h*ff/(kb*tc))
                return kb*(th*np.log(z)-tc*np.log(y))
            energy=h*f*(1/np.expm1(h*f/(kb*th))-1/np.expm1(h*f/(kb*tc)))
            ec=h*fc*(1/np.expm1(h*fc/(kb*th))-1/np.expm1(h*fc/(kb*tc)))
            return np.dot(w,thermal(f).sum(axis=1))-3*thermal(fc),np.dot(w,energy.sum(axis=1))-3*ec
        def force(step):
            return -(free(step)[0]-free(-step)[0])*1e18/(2*step*length)
        s=2e-4
        u=force(s)
        fine=force(s/2)
        result=fine+(fine-u)/3
        return result,free(0.)[1]

    n=cfg["new_size"]
    axis=4*np.sin(np.pi*np.arange(1,1+n//2)/n)**2
    weights=np.array([value(n,selector=j)[0] for j in range(1,n//2+1)])
    def calibration(v,g):
        z=f0*math.sqrt(2*v)
        fmin,fmax=[z*math.sqrt(1+lam*v*(1+s*xcal*g)**2) for s in (-1,1)]
        err=2*df*(fmax+fmin)/(8*xcal*f0**2*lam*v*v)
        return fmax-fmin,err
    options=[]
    for j in (1,3,5):
        selected=np.array([2,4,6,j])-1
        xs=axis[selected]
        coefs=np.array([np.prod([(axis-b)/(a-b) for k,b in enumerate(xs) if k!=i],axis=0)
                        for i,a in enumerate(xs)])
        errors=np.array([calibration(v,1.)[1] for v in xs])
        errors[2]=1/abs(cargo_gain)
        radius=np.sum(abs(coefs@weights)*errors)
        options.append({"one_extra_harmonic":j,"cubic_force_calibration_halfwidth_aN":radius})
    rows=[]
    for gamma,mixed in ((0,0),(1,0),(0,1)):
        force,heat=value(n,gamma,mixed)
        old_force,_=value(cfg["old_size"],gamma,mixed)
        gf=1+2*gamma
        gb=gf+1.5*mixed
        face,_=calibration(2,gf)
        body=math.sqrt(3/2)*calibration(2,gb)[0]
        if mixed==0:
            np.testing.assert_allclose(force,weights@(1+gamma*(axis-1)*(axis-3)*(axis-4)),atol=5e-6)
        rows.append({"twelfth_size_force_aN":force,"old_force_aN":old_force,
                     "new_heat_J":heat,"gamma":gamma,"mixed_response":mixed,
                     "face_plus_minus_shift_MHz":face/1e6,"body_plus_minus_shift_MHz":body/1e6})
    assert rows[0]["face_plus_minus_shift_MHz"]==rows[2]["face_plus_minus_shift_MHz"]
    assert abs(rows[0]["twelfth_size_force_aN"]-rows[2]["twelfth_size_force_aN"])>100
    return {"retained_thermal_modes":2*(n**3-1)-3,"thermal_force_shell_weights_aN":weights.tolist(),
            "cubic_constant_nominal_choices":options,"examples":rows}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b): compare(u,v)
    else:
        # Finite difference across BLAS implementations.
        np.testing.assert_allclose(a,b,rtol=8e-8,atol=0)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    result=calculate()
    if args.check:
        compare(result,read(HERE/"independent_results.json"))
        print("3699 transverse characteristic roots, free-energy forces and face-blind deformation verified")
    else:
        print(json.dumps(result,indent=2))
