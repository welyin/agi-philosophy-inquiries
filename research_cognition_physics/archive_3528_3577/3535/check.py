"""Neutral sectors of the six-dimensional Maxwell-monopole sphere at fixed flux."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
D=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))


def force_correction(x):
    return (1+x)*math.exp(-x)/2


def threshold(eps):
    lo, hi = 0., 50.
    for _ in range(75):
        x = (lo + hi)/2
        if force_correction(x) > eps:
            lo = x
        else:
            hi = x
    return (lo + hi)/2


def sphere_factor(a):
    # Uniform positive density averaged over the spherical Yukawa kernel.
    return 3*(a*math.cosh(a)-math.sinh(a))/a**3


def exterior_yukawa(x,a):
    z,w=np.polynomial.legendre.leggauss(24)
    radius=(1+z)*a/2
    sep=np.sqrt(x*x+radius[:,None]**2-2*x*radius[:,None]*z[None,:])
    return 3/(4*a**2)*np.sum((w*radius**2)[:,None]*w*np.exp(-sep)/sep)


def compute():
    n0 = D["flux_integer"]
    charge = D["minimal_electric_charge_M6_inverse"]
    flux = n0/(2*charge)
    r = abs(flux)
    assert math.isclose(2*r*r*D["lambda6"],1.)
    planck = math.sqrt(4*math.pi)*r
    v0 = 4*math.pi
    g4 = 1/(8*math.pi*planck**2)
    m = D["neutral_scalar_mass"]
    mwrap = 4*math.pi*r*r*D["wrapped_tension_over_M6_cubed"]
    assert math.isclose(m,mwrap)
    def potential(phi):
        y = math.exp(-phi/planck)
        return v0*y*math.expm1(-phi/planck)**2/2
    delta = .0001*planck
    mass_sq = (potential(delta)+potential(-delta)-2*potential(0.))/delta**2
    assert abs(mass_sq*r*r-1)<1e-7
    sectors = []
    for n in D["new_flux_sectors"]:
        h = n/n0
        disc = 4-3*h*h
        if disc < 0:
            sectors.append({"n":n,"has_local_min":False})
            continue
        y = (2+math.sqrt(disc))/(3*h*h)
        vee = y/2-y*y+h*h*y**3/2
        curvature = y*y*(-2+3*h*h*y)
        sectors.append({"n":n,"has_local_min":True,"internal_radius_over_reference":1/math.sqrt(y),
                        "V_over_4pi_M6four":vee,"radion_mass_sq_times_reference_Rsq":curvature})
    cases=[]
    a,b=D["source_radius_over_R"],D["probe_radius_over_R"]
    fac=sphere_factor(a)*sphere_factor(b)
    for x in D["distance_over_R"]:
        y=force_correction(x)
        assert abs(exterior_yukawa(x,a)*x*math.exp(x)-sphere_factor(a))<1e-10
        def potential_norm(t,sign):
            return -(1+sign*math.exp(-t)/2)/t
        h=.00001
        for sign in [1,-1]:
            fd=(potential_norm(x+h,sign)-potential_norm(x-h,sign))/(2*h)
            assert abs(x*x*fd-1-sign*y)<1e-8
        cases.append({"r_over_R":x,"slow_like":1+y,"slow_unlike":1-y,
                      "eta_two_slow_probes":2*y, "lens_over_like_mass_calibration":1/(1+y),
                      "lens_over_unlike_mass_calibration":1/(1-y),
                      "finite_balls_slow_like":1+y*fac, "finite_balls_slow_unlike":1-y*fac})
    decay=1/(64*math.pi*r**3*planck**2)
    return {"flat_vacuum":{"R_M6":r,"M4_over_M6":planck,"G4_M6sq":g4,"radion_mass_over_M6":1/r,
             "first_tensor_KK_over_M6":math.sqrt(2)/r,"barrier_V_over_4pi_M6four":2/27,
             "radion_to_two_photons_partial_width_over_mass":decay*r,
             "wrapped_mass_equal_scalar":mwrap,"source_schwarzschild_radius_over_R":2*g4*m/r},
            "other_flux_fixed_bulk_parameters":sectors,"force_and_light":cases,
            "two_ball_scalar_form_factor":fac,
            "r_over_R_for_single_force_error":{str(e):threshold(e) for e in D["target_single_force_fractions"]},
            "frequency_tests":[{"omega_R":f,"radion_inverse_decay_length_R":math.sqrt(max(0,1-f*f)),
             "radion_real_k_R":math.sqrt(max(0,f*f-1)),"tensor_zero_real_k_R":f}
             for f in D["frequency_over_radion_mass"]]}


def canonical(obj):
    if isinstance(obj,dict):
        return {k:canonical(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [canonical(v) for v in obj]
    if isinstance(obj,float):
        return float(format(obj,".10g"))
    return obj


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    path=HERE/"results.json"
    result=canonical(compute())
    if args.check:
        assert result==json.loads(path.read_text(encoding="utf-8"))
        print("3535 OK")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
