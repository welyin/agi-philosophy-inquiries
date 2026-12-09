"""Two positive-window lower bounds and a finite optical test of the actual staggered vertex."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
BASE=json.loads((HERE.parent/"../archive_3387_3421/3417"/"results.json").read_bytes())[-1]["root"]
CFG=json.loads((HERE/"inputs.json").read_bytes())
ALPHA=1/CFG["recoil_alpha_inverse"]["Rb2020"][0]
FACTOR=(ALPHA/np.pi)**2
BUDGET=CFG["comparison_tolerance_on_anomaly"]
U0,U1=1/16,1/8
XMAX=2/3


def rule(n, left, right):
    z,w=np.polynomial.legendre.leggauss(n)
    return (left+right)/2+(right-left)*z/2, w*(right-left)/2


def shell(r):
    endpoint=4*r*r*(1+U1*U1)+XMAX**2/(1-XMAX)
    lower=FACTOR*(U1**3-U0**3)*XMAX**3/(9*(1+U1*U1)**2.5*endpoint)
    def integrate(n):
        u,du=rule(n,U0,U1)
        x,dx=rule(n,0,XMAX)
        s=4*r*r*(1+u*u)
        kernels=x**2/(s[:,None]+x**2/(1-x))
        weight=u**2*(3+2*u**2)/(1+u**2)**2.5
        return FACTOR/3*np.dot(du*weight,kernels@dx)
    accurate=integrate(32)
    assert lower<accurate and math.isclose(accurate,integrate(16),rel_tol=1e-13)
    return dict(lower=lower, integral=accurate,
                threshold_energy_over_me=[2*r*math.sqrt(1+x*x) for x in (U0,U1)])


def spacelike(r,x):
    return FACTOR*x**3/(45*(r*r+x*x/(4*(1-x))))


def optical(m):
    a=2*np.cos(BASE["angle"])
    b=-2*np.sin(BASE["angle"])
    c=a+3*b
    def f(k):
        return a*np.sin(k)+b*np.sin(3*k)
    def slope(k):
        return a*np.cos(k)+3*b*np.cos(3*k)
    def invert(p):
        # Near-node inverse, monotone on the reduced zone.
        k=p/c
        for _ in range(6):
            k-=(f(k)-p)/slope(k)
        return k
    edge=invert(m*U1)
    speed=slope(edge)/c
    assert a+27*b-36*b*math.sin(edge)**2<0
    cos, weights=rule(24,-1,1)
    az=2*np.pi*(np.arange(48)+.5)/48
    transverse=np.sqrt(1-cos[:,None]**2)
    n=np.stack([transverse*np.cos(az),transverse*np.sin(az),np.broadcast_to(cos[:,None],(24,48))],axis=2)
    means=[]
    for u in [U0,(U0+U1)/2,U1]:
        p=m*u*n
        jac=slope(invert(p))/c
        vector=jac[:,:,0]**2/np.prod(jac,axis=2)
        spin=1-u*u*n[:,:,0]**2/(1+u*u)
        mean=np.sum(weights[:,None]*spin*vector)/np.sum(weights[:,None]*spin)
        assert speed**-2 <= vector.min()+1e-12 and vector.max()<=speed+1e-12
        means.append(mean)
    return dict(lattice_mass=m, max_abs_k=edge, max_slope_ratio=speed,
                rigorous_optical_ratio_bounds=[1/speed**2,speed], weighted_shell_ratios=means)


def run():
    ms=sorted(BASE["masses"])
    r=ms[1]/ms[0]
    lo,hi=shell(1),shell(r)
    floor=3*lo["lower"]+4*hi["lower"]
    both=3*lo["integral"]+4*hi["integral"]
    lower=3*spacelike(1,XMAX)+4*spacelike(r,XMAX)
    mass_models=[]
    for xmax in [XMAX,.95,.99]:
        for count in (1,7):
            rmin=math.sqrt(count*FACTOR*xmax**3/(45*BUDGET)-xmax**2/(4*(1-xmax)))
            mass_models.append(dict(species=count,xmax=xmax,minimum_common_mass_over_me=rmin))
    return dict(ratio=r, u_window=[U0,U1], euclidean_q2_max_over_me2=XMAX**2/(1-XMAX),
                conditional_budget=BUDGET, light=lo, heavy=hi, shell_analytic_floor=floor,
                shell_by_positive_quadrature=both,shell_charge_upper=math.sqrt(BUDGET/floor),
                spacelike_floor=lower, spacelike_charge_upper=math.sqrt(BUDGET/lower),
                equal_mass_alternative=mass_models,optical=[optical(m) for m in ms],
                same_ward_form_factor_spectral_max=U1**4)


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-9,abs_tol=1e-22)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=run()
    path=HERE/"independent_results.json"
    if args.check:
        assert close(result,json.loads(path.read_bytes()))
        print("3492 independent OK: soft pair production, spacelike bound and heavy-mass/charge alternatives")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
