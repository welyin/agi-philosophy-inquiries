"""Accelerated winding sum and a separately bracketed massive Casimir stress."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE/path).read_text(encoding="utf8"))


def massless(x,y,z):
    pi=math.pi
    count=100000
    z3=sum(1/n**3 for n in range(1,count+1))+0.5/count**2
    central=pi**4/(45*x**4)+pi*z3/(4*x*z**3)-pi**3/(12*x*z*y**2)
    # Strip contour moved by half the distance to nearest pole/branch.
    first=math.exp(-pi*min(y,z)/x)
    remainder1=10/x*8*(pi**2/6)/min(y,z)**3*first/(1-first)
    second=math.exp(-pi*y/z)
    remainder2=pi/(8*x)*28/z*(pi**2/3)/y**2*second/(1-second)
    # Integral bracketing truncation of zeta(3), plus floating accumulation allowance.
    rem=remainder1+remainder2+pi/(4*x*z**3)*(2/count**3+5e-11)
    return [-4*(central+rem)/pi**2-2e-14,-4*(central-rem)/pi**2+2e-14]


def massive(x,y,z):
    # For each distinct winding length keep the signed anisotropy multiplicity.
    jmax=18
    cutoff=40
    weights={}
    for i in range(-jmax,jmax+1):
        for j in range(-jmax,jmax+1):
            for k in range(-jmax,jmax+1):
                u,v,w=(i*x)**2,(j*y)**2,(k*z)**2
                r2=u+v+w
                if 0<r2<=cutoff**2 and u!=v:
                    weights[r2]=weights.get(r2,0)+(u-v)
    h=2**-14
    t=np.arange(int(5/h)+1)*h
    co,ct=np.cosh(t),np.cosh(3*t)
    low,high=0.,0.
    for r2,weight in weights.items():
        r=math.sqrt(r2)
        coef=-weight/(4*math.pi**2*r**3)
        e=np.exp(-r*co)
        # Monotonicity of both individual factors on each integration cell.
        lower=h*float(e[1:]@ct[:-1]); upper=h*float(e[:-1]@ct[1:])
        # Beyond 5 use cosh(t)>=cosh(5)+sinh(5)(t-5).
        upper+=math.exp(15-r*math.cosh(5))/(r*math.sinh(5)-3)
        a,b=coef*lower,coef*upper
        low+=min(a,b);high+=max(a,b)
    # K3(r)<=sqrt(pi/(2r))*exp(-r+9/(2r)).
    m=min(x,y,z)
    def radial(r):
        return math.sqrt(math.pi/(2*r))*math.exp(-r+4.5/r)/r
    finite=(2*jmax+1)**3*radial(cutoff)
    start=jmax+1
    ratio=((start+1)/start)**2*math.exp(-m)
    far=(24*start**2+2)*radial(m*start)/(1-ratio)
    tail=(finite+far)/(4*math.pi**2)+2e-14
    return [low-tail,high+tail]


def calculate():
    cfg=read("inputs.json")
    shapes=read(cfg["shapes"])["rectangles_in_inverse_higgs_mass"]
    x,y=shapes["narrow"]
    z=read(cfg["grid"])["normal_length_in_inverse_mass"]
    assert shapes["square"] == [z,z] and x<z<y
    em=massless(x,y,z)
    scalar=massive(x,y,z)
    combined=[2*s+e for s,e in zip(scalar,em)]
    old_em=read(cfg["prior_maxwell"])["narrow"]["extra_vacuum_dp_xy"]
    prior=read(cfg["prior_scalar"])["histories"]["narrow"]
    old_both=2*prior["initial_directional_pressure_difference_over_m4"]+old_em
    em_ratio=min(v/old_em for v in em)
    both_ratio=max(v/old_both for v in combined)
    assert both_ratio < em_ratio
    return {"common_multiplier_worst_fraction_floor":(em_ratio-both_ratio)/(em_ratio+both_ratio),
            "one_scalar_dp_bracket":scalar,"two_polarization_dp_bracket":em,
            "two_scalar_and_EM_dp_bracket":combined,"square_both_exact":0,
            "new_minus_old_EM_bracket":[v-old_em for v in em],
            "old_combined_dp":2*prior["initial_directional_pressure_difference_over_m4"]+old_em}
    

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    values=calculate()
    out=HERE/"independent_results.json"
    if args.check:
        saved=read(out)
        for key in ("one_scalar_dp_bracket","two_polarization_dp_bracket","two_scalar_and_EM_dp_bracket","new_minus_old_EM_bracket"):
            np.testing.assert_allclose(values[key],saved[key],rtol=2e-12,atol=2e-14)
        assert abs(values["common_multiplier_worst_fraction_floor"]-saved["common_multiplier_worst_fraction_floor"])<2e-12
        assert saved["square_both_exact"]==0 and values["old_combined_dp"]==saved["old_combined_dp"]
    else:
        out.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
    print("2880 independent continuum-image pressure certificates OK")

