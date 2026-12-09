"""Weak hot gauge probes and a finite mass test for a pair of Wilson sectors."""
import argparse
from fractions import Fraction as F
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def chiral_pressure(z):
    # Massive complex scalar and Weyl partner; zero chemical potentials.
    n, xmax = 8000, 50.
    dx = xmax/n
    def integrand(x):
        if x == 0:
            return 0.
        q=math.exp(-math.hypot(x,z))
        return x*x*(math.log1p(q)-math.log1p(-q))
    vals=(integrand(j*dx)*(4 if j%2 else 2) for j in range(1,n))
    return (math.fsum(vals)+integrand(xmax))*dx/(3*math.pi**2)


def trace_indices(reps):
    sums = [F(0),F(0),F(0)]
    for mult,color,weak,y in reps:
        sums[0] += mult*F(3,5)*y*y*color*weak
        if weak==2:
            sums[1] += F(mult*color,2)
        if color==3:
            sums[2] += F(mult*weak,2)
    return sums


def run():
    family=[(3,3,2,F(1,6)),(3,3,1,F(-2,3)),(3,3,1,F(1,3)),
            (3,1,2,F(-1,2)),(3,1,1,F(1))]
    addon={4:[(2,1,2,F(1,2))],6:[(2,3,1,F(1,3))]}
    rows={}
    for k,extra in addon.items():
        sums=trace_indices(family+extra)
        coeff=[(v+adj)/2 for v,adj in zip(sums,(0,2,3))]
        rows[str(k)]={"electric_mass_squared_over_g_i_squared_T2":[str(v) for v in coeff],
                      "normalized_color_weak_electric_mass_ratio":math.sqrt(float(coeff[2]/coeff[1]))}
    one=math.pi**2/24
    assert abs(chiral_pressure(0)-one)<2e-9
    def delta_f(z):
        return 4*one-6*chiral_pressure(z)
    lo,hi=0.,4.
    assert delta_f(lo)<0<delta_f(hi)
    for _ in range(48):
        mid=(lo+hi)/2
        if delta_f(mid)>0:
            hi=mid
        else:
            lo=mid
    return {"hot_massless_visible_spectra":rows,"one_chiral_pressure_over_T4":one,
            "triplet_mass_over_T_at_equal_pressure_for_massless_doublets":(lo+hi)/2,
            "f6_minus_f4_over_T4_by_triplet_mass_over_T":
                {str(z):delta_f(z) for z in (0,1,2,3)}}


def rounded(v):
    if isinstance(v,dict):
        return {k:rounded(x) for k,x in v.items()}
    if isinstance(v,float):
        return float(f"{v:.10g}")
    return v


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    arg=p.parse_args()
    r=rounded(run())
    out=HERE/"independent_results.json"
    if arg.check:
        assert json.loads(out.read_text(encoding="utf-8"))==r
        print("3164 independent OK")
    else:
        out.write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")

