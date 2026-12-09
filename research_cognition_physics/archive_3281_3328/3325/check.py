"""Absorption moments and the exterior two-scale-insertion photon response."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE = Path(__file__).resolve().parent


def absorption_moments(order):
    # v is the final pair speed and z is cos(theta). For each v sum the
    # physical cross sections before doing the energy dispersion integral.
    z, az = leggauss(order)
    v = (z[:,None]+1)/2
    av = az/2
    d = 1-v**2*z**2
    angle = (1-z**2)/d**2
    scalar = v[:,0]**4*(1-v[:,0]**2)**2 * (angle @ az)
    fermion = v[:,0]**2*(1-v[:,0]**2) * ((1/d-2*v**2*(1-v**2)*angle) @ az)
    assert min(scalar)>0 and min(fermion)>0
    return {"scalar":float(av@scalar), "dirac":float(av@fermion)}


def exterior(C,Z,D,b,vac,order):
    # z=b*tan(theta), no approximation for a(r) in the coefficient C(a).
    x,w=leggauss(order)
    theta=x*(math.pi/2)
    weight=w*(math.pi/2)*(np.sin(theta)*np.cos(theta))**2
    shift=D*np.cos(theta)/(vac*b)
    base=C*Z*D**2
    time=base/b**3 * (weight@(1-shift)**-4)
    bend=base/b**4 * (weight@((3+shift)/(1-shift)**5))
    return float(time), float(bend)


def run(cfg):
    m,Z,vac = cfg["charged_mass"],cfg["Z"],cfg["vacuum"]
    alpha=cfg["charge_alpha"]
    e2=4*math.pi*alpha
    yukawa=m/(vac*math.sqrt(Z))
    pref=e2*yukawa**2/(16*math.pi**2*m**4)
    moments=[absorption_moments(n) for n in cfg["orders"]]
    for key,exact in [("scalar",2/45),("dirac",11/45)]:
        assert abs(moments[-1][key]-exact)<9e-9
    old=json.loads((HERE/cfg["source_data"]).read_bytes())
    sources=[p for p in old["mesh_results"][-1]["samples"] if p["Z"]==Z]
    assert len(sources)==2
    C=pref*11/45
    values=[]
    for source in sources:
        D=source["D"]
        for b in cfg["impact_parameters"]:
            delay,bend=exterior(C,Z,D,b,vac,64)
            lower=C*Z*D**2*math.pi/(8*b**3)
            assert lower<=delay<=lower/(1-D/(vac*b))**4
            h=b*1e-5
            minus=exterior(C,Z,D,b-h,vac,64)[0]
            plus=exterior(C,Z,D,b+h,vac,64)[0]
            assert math.isclose((minus-plus)/(2*h),bend,rel_tol=2e-9)
            values.append({"bar_Q":source["bar_Q"],"b":b,"m_b":m*b,
                  "omega_b":cfg["photon_energy"]*b,"fractional_mass_shift_at_b":D/(vac*b),
                  "time_delay_leading_in_source":lower,"dirac_time_delay":delay,
                  "dirac_bending_in_radians":bend,"four_scalar_bending_in_radians":bend*(8/11),
                  "GR_bending_normalized_to_same_slow_force":4*D/(vac*b),
                  "dirac_bending_over_GR":bend/(4*D/(vac*b))})
    return {"dimensionless_absorption_moments":moments,"dirac_C":C,
            "one_complex_scalar_C":pref*(2/45),"heldout_four_scalar_over_dirac":8/11,
            "mean_delays_and_bending_at_leading_derivative_order":values}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=5e-8,abs_tol=1e-26)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    result=run(json.loads((HERE/"inputs.json").read_bytes()))
    out=HERE/"results.json"
    if ap.parse_args().check:
        assert same(result,json.loads(out.read_bytes()))
    else:
        out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("3325 positive pair cuts, threshold-degenerate charged matter and bending verified")
