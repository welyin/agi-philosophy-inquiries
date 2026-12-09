"""Positive finite-region Coulomb bound without a quadrature of the Brillouin-zone kernel."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def run():
    source = HERE.parent / "../archive_3387_3421/3417" / "results.json"
    base = json.loads(source.read_bytes())[-1]["root"]
    angle = base["angle"]
    a,b=2*math.cos(angle),-2*math.sin(angle)
    v0=a+3*b
    radii=[.015,.03,.06,.12,.24]
    scales=[1.,1e-4,1e-16,1e-32,1e-38,1e-40,1e-60]
    target_inverse=137.
    def lower(scale,rho):
        low=a*math.cos(rho)+3*b
        high=a+3*b*math.cos(3*rho)
        assert 0<low<=v0<=high
        val=0.
        for mass0 in base["masses"]:
            chi=high*rho/(scale*mass0)
            val+=math.asinh(chi)-chi/math.hypot(1.,chi)
        return 2*low*low*val/(3*math.pi**2*high**3)
    def best(r):
        x=[lower(r,rho) for rho in radii]
        k=int(np.argmax(x))
        return x[k],radii[k]
    rows=[]
    for r in scales:
        eps,rho=best(r)
        inv=4*math.pi*v0*eps
        rows.append(dict(mass_scale=r, ball_radius=rho, permittivity_lower=eps, inverse_alpha_lower=inv,
                         normalized_Coulomb_energy_upper=1/eps))
    assert rows[-1]["inverse_alpha_lower"]>target_inverse>rows[1]["inverse_alpha_lower"]
    left,right=0.,60.
    for _ in range(70):
        z=(left+right)/2
        if 4*math.pi*v0*best(10**(-z))[0] > target_inverse:
            right=z
        else:
            left=z
    # Independent finite-zone integration of the small-mass-finite result at r=1.
    k=(np.arange(48)+.5)*np.pi/96
    f=a*np.sin(k)+b*np.sin(3*k)
    g=a*np.cos(k)+3*b*np.cos(3*k)
    xx,yy,zz=np.ix_(f*f,f*f,f*f)
    eps=0.
    for mass0 in base["masses"]:
        w=mass0**2+xx+yy+zz
        eps+=np.mean(g[:,None,None]**2/(4*w**1.5)*(1-xx/w))
    assert eps>best(1.)[0] and abs(eps-base["electric"])<2e-7
    return dict(primitive_velocity=v0, target_inverse_for_illustration=target_inverse, rows=rows,
                certified_exclusion_for_minus_log10_scale_above=right,
                epsilon_r1_quarter_mesh=float(eps))


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return np.isclose(a,b,rtol=1e-9,atol=2e-12)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    vals=run()
    dst=HERE/"independent_results.json"
    if ap.parse_args().check:
        assert close(vals,json.loads(dst.read_bytes()))
    else:
        with dst.open("x",encoding="utf8") as out:
            out.write(json.dumps(vals,indent=2)+"\n")
    print("positive infrared shell and same unit-charge Coulomb comparator verified")
