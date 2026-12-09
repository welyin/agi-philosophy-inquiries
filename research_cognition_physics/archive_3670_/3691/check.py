"""Interval bounds on the wavevector direction for a stable anisotropic band."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def calculate():
    cfg = read(HERE / "inputs.json")
    prior = read(HERE / cfg["previous"])
    quartz = read(HERE / cfg["timing"])
    m = prior["light_mass_MeV"]
    bmin,bmax = prior["bandwidth_MeV"]
    wl,wh = prior["stability_momentum_window_MeV"]
    s = cfg["trial_s_MeV"]
    qlo,qhi = prior["momentum_bracket_MeV"]
    za,zb = cfg["redshift_range"]
    ref = quartz["flat_FLRW"]
    h0 = ref["H0_km_s_Mpc"]/ref["Mpc_km"]
    def h(z):
        return np.sqrt(ref["omega_m"]*(1+z)**3+ref["omega_lambda"])
    def chord_floor(p):
        return p*(1-p*p/(24*bmin*bmin))
    pmax = wh+s
    lower_factor = 1-pmax**2/(30*bmin**2)
    upper_factor = 1/(1-pmax**2/(48*bmin**2))
    ml = .5*m*m*(1/chord_floor(wl-s)+1/chord_floor(s))
    mu = .5*m*m/chord_floor(s)
    def lo_def(q,kappa=1/3):
        return kappa*(q-s)**3*lower_factor/(24*bmax**2)-ml
    def hi_def(q,kappa=1.):
        return kappa*(q+s)**3*upper_factor/(24*bmin**2)+mu
    assert lo_def(wl)>0
    assert qlo-lo_def(qlo)<cfg["measured_energy_interval_MeV"][0]
    assert qhi-hi_def(qhi)>cfg["measured_energy_interval_MeV"][1]
    assert wl<=qlo and qhi*(1+zb)<wh
    # Rectangles with left-endpoint numerator and right-endpoint denominator
    # give a lower sum regardless of monotonicity of their quotient.
    z = np.linspace(0,za,257)
    t = s/qlo
    derivative_integral = np.diff(z)@((1+z[:-1]-t)**2/h(z[1:]))
    coefficient = (lower_factor*((1-t)**3+3*derivative_integral)
                   -upper_factor*(1+t)**3)/24
    fraction = coefficient*(qlo/bmax)**2/3-(ml+mu)/qlo
    zz = np.linspace(0,zb,257)
    flight_upper = np.diff(zz)@(1/h(zz[:-1]))
    budget = prior["arrival_window_s"]*(1+1e-12)
    one_minus_cos = (fraction-h0*budget)/flight_upper
    assert 0<one_minus_cos<1
    min_angle = np.degrees(2*math.asin(math.sqrt(one_minus_cos/2)))
    measured = cfg["reported_event"]["pass8_angle_deg"]
    assert min_angle>measured+.25
    # Evaluate the actual matched pole on several directions using its vector
    # group velocity. Integrate the redshifting comoving wavevector exactly
    # as a three-vector, retaining any transverse walk-off.
    x,w = np.polynomial.legendre.leggauss(96)
    z = za*(x+1)/2
    w = w*za/(2*h(z))
    tests=[]
    for line in ([1,0,0],[1,1,1],[1,2,4]):
        n=np.asarray(line,dtype=float)/np.linalg.norm(line)
        for b in (bmin,bmax):
            k=qlo*(1+z[:,None])*n
            chord=2*b*np.sin(k/(2*b))
            v=b*np.sin(k/b)/np.linalg.norm(chord,axis=1)[:,None]
            path=w@v
            duration=w.sum()
            rad_loss=duration-path@n
            tilt=math.atan2(np.linalg.norm(np.cross(path,n)),path@n)
            assert rad_loss>=fraction
            tests.append({"direction":line,"B_MeV":b,
                          "radial_shortfall_s":rad_loss/h0,
                          "end_to_end_shortfall_s":(duration-np.linalg.norm(path))/h0,
                          "wavevector_to_chord_deg":math.degrees(tilt)})
    return {"round":3691,"minimum_deficit_over_window_MeV":lo_def(wl),
            "max_matter_momentum_MeV":pmax,"min_H0_radial_shortfall":fraction,
            "radial_shortfall_lower_seconds":fraction/h0,
            "H0_conformal_duration_upper":flight_upper,
            "necessary_minimum_angle_deg":min_angle,
            "required_error_beyond_reported_pass8_offset_deg":min_angle-measured,
            "registered_angle_budget_deg":.25,"test_matched_pole":tests}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            compare(a[key],b[key])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for left,right in zip(a,b):
            compare(left,right)
    else:
        np.testing.assert_allclose(a,b,rtol=2e-10,atol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=calculate()
    if args.check:
        compare(out,read(HERE/"results.json"))
        print("3691 anisotropic radial bounds, flight geometry and numerical rays passed")
    else:
        print(json.dumps(out,indent=2))
