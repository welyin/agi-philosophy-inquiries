"""Local asymmetric threshold test before cosmological timing; MeV and seconds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def energy(x,d,B,m):
    return math.hypot(m,2*math.sqrt(d)*B*math.sin(x/(2*math.sqrt(d)*B)))


def lower_chord(x,d,b):
    return x*(1-x*x/(24*d*b*b))


def run():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    m=cfg["light_mass_MeV"]
    b0,b1=cfg["bandwidth_MeV"]
    lo,hi=cfg["stability_momentum_window_MeV"]
    t=cfg["outgoing_charge_momentum_MeV"]
    r=t/lo
    coefficient=(1-r)**3/24-(1+r)**3/72-(hi/b0)**2/1920
    E_soft_uncert=m*m/lower_chord(t,1,b0)
    E_hard_uncert=m*m/(2*lower_chord(lo-t,1,b0))
    gap=coefficient*lo**3/b1**2-E_soft_uncert-E_hard_uncert
    points=[]
    for q in (lo,28000.,35000.,hi):
        for b in (b0,b1):
            # Exact selected one-photon energy bounds at identical |q|.
            U=energy(q-t,1,b,m)+energy(t,1,b,m)
            L=energy(q+t,3,b,m)-energy(t,3,b,m)
            points.append({"q_MeV":q,"B_MeV":b,"L_minus_U_MeV":L-U})
            assert L-U>=gap>.5

    qlo,qhi=cfg["momentum_bracket_MeV"]
    h0=cfg["H0_km_s_Mpc"]/cfg["Mpc_km"]
    z=cfg["redshift"]
    a=1+z
    h=math.sqrt(cfg["Omega_m"]*a**3+cfg["Omega_Lambda"])
    # First use endpoints from the symmetric pair and the specified charged beam.
    coeff=(a**3*(1-(a*qhi/b0)**2/320)/(96*h)
           -(1+t/qlo)**3/72)
    mass_term=(m*m/(h*lower_chord(a*qlo/2,1,b0))
               +m*m/(2*lower_chord(t,3,b0)))
    deficit=(coeff*qlo*qlo/b1**2-mass_term/qlo)/h0
    assert deficit>9e12 and qhi*a<=hi
    # Explicit nonempty weakened class on the registered high-energy band.
    # Its axis symmetric pair and the nominated diagonal emitter give only
    # endpoints, with no demand of full photon stability against actual pairs.
    k=.012
    sym_upper_coeff=1/96
    # To put deficit k q^3/B^2 below Dmax, lower-bound Dmax by the diagonal
    # cubic kinetic loss, subtract the soft chord loss and high mass correction.
    diag_lower_coeff=(1-(hi+t)**2/(240*b0**2))/72
    diag_lower_coeff-= (t/lo)**3/72
    diag_lower_coeff-= (m*m/(2*lower_chord(lo+t,3,b0)))*b1*b1/lo**3
    assert sym_upper_coeff < k < diag_lower_coeff and 1-3*k*(hi/b0)**2>0
    # Group-speed integral for this specified high-energy example only.
    nodes,weights=np.polynomial.legendre.leggauss(40)
    zvals=(nodes+1)*z/2
    example=float(z/2*weights@(3*k*((1+zvals)*qlo/b1)**2/
                             (h0*np.sqrt(cfg["Omega_m"]*(1+zvals)**3+cfg["Omega_Lambda"]))))
    assert example>deficit
    return dict(local_threshold_gap_lower_MeV=gap,coefficient=coefficient,
                exact_threshold_examples=points,weak_symmetric_deficit_lower_lightseconds=deficit,
                weak_example_coefficient=k,weak_example_integrated_lightseconds=example,
                weak_example_upper_allowed_coefficient_lower=diag_lower_coeff)


def same(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x: same(x[k],y[k])
    elif isinstance(x,list):
        assert len(x)==len(y)
        for a,b in zip(x,y): same(a,b)
    else:
        assert math.isclose(x,y,rel_tol=1e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    value=run()
    if args.write:
        (HERE/"independent_results.json").write_text(json.dumps(value,indent=2)+"\n",encoding="utf8")
    if args.check:
        same(value,json.loads((HERE/"independent_results.json").read_text(encoding="utf8")))
        print("3688 local asymmetric gap and weakened timing family passed")
    else:
        print(json.dumps(value,indent=2))
