"""Independent radial-pressure and clock check for the same magnetic inventories."""
import argparse
import hashlib
import json
from math import log, pi, sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())
DATA=json.loads((HERE/"results.json").read_bytes())


def integrate(a,b,f,order):
    nodes,w=np.polynomial.legendre.leggauss(order)
    r=(a+b)/2+(b-a)*nodes/2
    return (b-a)*np.dot(w,r/f(r)**1.5)/2


def tidy(n):
    return float(format(n,".12g"))


def calc():
    from fractions import Fraction
    a,b,c=CFG["area_radii"]
    g,cosm=CFG["model_G"],CFG["model_Lambda"]
    boundary=.02
    rho=cosm/(8*pi*g)
    cases={}
    all_k={0:0.}
    all_k.update({int(n):float(Fraction(v["K"])) for n,v in DATA["sectors"].items()})
    mmax=max(CFG["integration_mass_by_n"].values())
    kmax=max(all_k.values())
    fmin=1-2*g*mmax/a-cosm*c*c/3
    fmax=1+pi*g*kmax/a**2
    zmin=1-(cosm/2)*(1+boundary)*sqrt(fmax)*(c*c-a*a)/(2*fmin**1.5)
    pmin=(1+boundary)*sqrt(fmin/fmax)-1
    pmax=(1+boundary)*sqrt(fmax/fmin)/zmin-1
    assert fmin>0 and zmin>0 and 0<pmin<boundary<pmax<1/3
    for n, strength in all_k.items():
        mass=CFG["integration_mass_by_n"][str(n)]
        def f(r):
            return 1-2*g*mass/r+pi*g*strength/r**2-cosm*r**2/3
        def enclosed_mass(r):
            return mass-pi*strength/(2*r)+4*pi*rho*r**3/3
        for r in np.linspace(a,c,83):
            assert abs(1-2*g*enclosed_mass(r)/r-f(r))<3e-15
        def quad(lo,hi):
            v=integrate(lo,hi,f,48)
            assert abs(v-integrate(lo,hi,f,24))<2e-12
            # Intervals for F on every cell, independent of higher quadrature.
            bins=np.linspace(lo,hi,4097)
            l,h=bins[:-1],bins[1:]
            fl=1-2*g*mass/l+pi*g*strength/h**2-cosm*h*h/3-2e-14
            fh=1-2*g*mass/h+pi*g*strength/l**2-cosm*l*l/3+2e-14
            weight=(h*h-l*l)/2
            low,up=np.sum(weight/fh**1.5),np.sum(weight/fl**1.5)
            assert low <= v <= up and up-low<.001
            return v
        left,right=quad(a,b),quad(b,c)
        # Here psi(c)=0 only fixes the normalization of static time.
        hconst=4*pi*g*rho*(1+boundary)*sqrt(f(c))
        z={a:1-hconst*(left+right), b:1-hconst*right, c:1.}
        for r in (a,b,c):
            p_over_r=(1+boundary)*sqrt(f(c)/f(r))/z[r]-1
            assert pmin<=p_over_r<=pmax
        ratio=right/(left+right)
        assert abs(1-z[b]-(1-z[a])*ratio)<3e-16
        cases[str(n)]={"pure_clock_inner_to_outer":tidy(sqrt(f(a)/f(c))),
                       "fluid_clock_inner_to_outer":tidy(z[a]*sqrt(f(a)/f(c))),
                       "pure_clock_middle_to_outer":tidy(sqrt(f(b)/f(c))),
                       "fluid_clock_middle_to_outer":tidy(z[b]*sqrt(f(b)/f(c))),
                       "outer_normalized_Z_at_a_b":[tidy(z[a]),tidy(z[b])],
                       "Xi_a_c":tidy(-log(z[a])),"Xi_b_c":tidy(-log(z[b])),
                       "middle_holdout_fraction":tidy(ratio)}
    return {"common_fluid_density":tidy(rho),"bare_Lambda_competitor":0,
            "outer_fluid_pressure_over_density":boundary,"rigorous_continuum_p_over_rho_envelope":
            [tidy(pmin),tidy(pmax)],"same_spatial_metric_and_abelian_winding_all_sources":True,
            "cases":cases,"n1_separation_half_width_Xi":tidy(cases["1"]["Xi_a_c"]/2),
            "all_radii_max_rF_for_NEC_budget_upper":tidy(c*fmax)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=(json.dumps(calc(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("2024 radial pressure or independent clock prediction changed")
    else:
        path.write_bytes(data)
    print("2024 independent", hashlib.sha256(data).hexdigest()[:12])
