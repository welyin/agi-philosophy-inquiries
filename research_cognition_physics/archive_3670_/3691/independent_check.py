"""Stieltjes lower sums and a two-component ray whose angle is observable."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def calculate():
    cfg=read(HERE/"inputs.json")
    par=read(HERE/cfg["previous"])
    background=read(HERE/cfg["timing"])["flat_FLRW"]
    m=par["light_mass_MeV"]
    b0,b1=par["bandwidth_MeV"]
    qlo,qhi=par["momentum_bracket_MeV"]
    u,v=par["stability_momentum_window_MeV"]
    z0,z1=cfg["redshift_range"]
    t=cfg["trial_s_MeV"]
    H0=background["H0_km_s_Mpc"]/background["Mpc_km"]
    def weight(z):
        return 1/np.sqrt(background["omega_m"]*(1+z)**3+background["omega_lambda"])
    def chord_lower(k):
        return k*(1-(k/b0)**2/24)
    low=1-((v+t)/b0)**2/30
    high=1/(1-((v+t)/b0)**2/48)
    ml=m*m/2*(1/chord_lower(t)+1/chord_lower(u-t))
    mu=m*m/(2*chord_lower(t))
    grid=np.linspace(0,z0,4097)
    g=weight(grid)
    # Stieltjes lower sum: P is increasing, -g' is positive.
    P=(1+grid-t/qlo)**3
    numerator=(g[-1]*P[-1]+np.dot(P[:-1],-np.diff(g)))*low
    excess=(numerator-high*(1+t/qlo)**3)/24
    radial_floor=(qlo/b1)**2/3*excess-(ml+mu)/qlo
    zz=np.linspace(0,z1,4097)
    time_ceiling=np.dot(weight(zz[:-1]),np.diff(zz))
    angular_floor=math.degrees(math.acos(1-(radial_floor-H0*15.000001)/time_ceiling))
    assert angular_floor>.659
    # Reciprocal test pole on x. The low branch can be made exactly linear below 1 MeV.
    q0=30000.
    nodes,weights=np.polynomial.legendre.leggauss(100)
    z=z0*(nodes+1)/2
    weights=weights*weight(z)*z0/2
    duration=weights.sum()
    ray_x=np.dot(weights,np.cos(q0*(1+z)/(2*b1)))
    transverse=math.sqrt((duration-ray_x)*(duration+ray_x))/duration
    a=1e-12
    N=transverse/a
    fit_length=math.hypot(ray_x,transverse*duration)
    tilt=math.degrees(math.atan2(transverse*duration,ray_x))
    assert abs(fit_length-duration)<3e-16 and tilt>angular_floor
    r=math.sqrt(3)*b1
    base_max_charged=(2*r)/(math.hypot(m,2*r)+m)
    lower_emission_margin=chord_lower(24000)*(1-base_max_charged)
    lower_pair_margin=4*m*m/(math.hypot(2*m,75000)+75000)
    max_perturbation=75000*a
    assert max_perturbation<min(lower_emission_margin,lower_pair_margin)
    return {"angular_lower_deg":angular_floor,
            "radial_shortfall_lower_s":radial_floor/H0,
            "H0_elapsed_conformal_time_upper":time_ceiling,
            "example_axis_q0_MeV":q0,"example_B_MeV":b1,
            "example_observed_energy_MeV":2*b1*math.sin(q0/(2*b1)),
            "example_transverse_group_speed_over_c":transverse,
            "example_angular_frequency_N":N,"example_wavevector_offset_deg":tilt,
            "uniform_pair_margin_on_bump_MeV":lower_pair_margin,
            "uniform_charge_margin_on_bump_MeV":lower_emission_margin,
            "largest_pole_change_on_bump_MeV":max_perturbation}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    values=calculate()
    if args.check:
        ref=read(HERE/"independent_results.json")
        assert ref.keys()==values.keys()
        for key,value in values.items():
            np.testing.assert_allclose(value,ref[key],rtol=3e-11,atol=0)
        print("3691 radial integration, angle and stable timing counterexample verified")
    else:
        print(json.dumps(values,indent=2))
