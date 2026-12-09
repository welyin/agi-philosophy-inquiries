"""Independent spin/helicity integration and lab kinematics, in MeV."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def integrate(q0, q1, m, pion, alpha, slope, order):
    # x=q^2/M^2, z=cos(theta): both lepton helicity channels, two transverse
    # photon polarizations; normalize to the on-shell, identical-photon width.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    z, wz = np.polynomial.legendre.leggauss(5)
    v0, v1 = math.log(q0), math.log(q1)
    q = np.exp((v0+v1)/2 + nodes*(v1-v0)/2)
    x = (q/pion)**2
    y = (2*m/q)**2
    angular = (1 + z**2 + y[:, None]*(1-z**2)) @ wz
    differential = alpha/(4*math.pi)*(1-x)**3*(1+slope*x)**2*np.sqrt(1-y)*angular
    return float(weights @ differential * (v1-v0))  # dx/x=2 d(log q)


def analytic_lower(q0, q1, m, pion, alpha):
    # beta*(1+2m²/q²) reaches its minimum on the lower edge.
    y = (2*m/q0)**2
    lower_spin = (1+y/2)*math.sqrt(1-y)
    def primitive(x):
        return math.log(x)-3*x+1.5*x*x-x**3/3
    return 2*alpha/(3*math.pi)*lower_spin*(primitive((q1/pion)**2)-primitive((q0/pion)**2))


def lab_virtuality_error(p, mass, reconstructed, bandwidth):
    """Exact s_B-s_rec for p1=(+u,0,v), p2=(-u,0,v)."""
    transverse = math.sqrt(reconstructed**2/4-mass**2)
    longitudinal = math.sqrt(p**2-transverse**2)
    def one_minus_sinc2(x):
        if abs(x)<1.e-3:
            return x*x*(1/3+x*x*(-2/45+x*x/315))
        return 1-(math.sin(x)/x)**2
    return -4*sum(t*t*one_minus_sinc2(t/(2*bandwidth))
                  for t in (transverse,longitudinal))


def calculate():
    spec = json.loads((HERE.parent/"3674/inputs.json").read_bytes())
    source = json.loads((HERE.parents[1]/"archive_3143_3194/3186/inputs.json").read_bytes())
    m, pion = spec["reference_electron_mass_MeV"], 1000*source["m_pi0_GeV"]
    alpha, slope = 1/source["alpha_inverse"], source["NA62_dalitz_slope"][0]
    qlo = 15.
    point = integrate(qlo, pion, m,pion,alpha,0.,48)
    assert math.isclose(point,integrate(qlo,pion,m,pion,alpha,0.,24),rel_tol=1e-13)
    full = analytic_lower(qlo,pion,m,pion,alpha)
    sub = analytic_lower(qlo,50.,m,pion,alpha)
    upper = .003920 + 3*math.hypot(.000016,.000036)
    minimum_combined = .97**2*.90
    assert 0 < sub < full <= point
    assert sub * 2*minimum_combined > upper
    p, rec = 10000.,16.
    b0 = spec["minimum_hopping_MeV"]
    err = lab_virtuality_error(p,m,rec,b0)
    assert err < -rec**2
    lo, hi = b0,1e9
    for _ in range(90):
        b = (lo+hi)/2
        if abs(lab_virtuality_error(p,m,rec,b))>rec**2*.01:
            lo = b
        else:
            hi = b
    return {"one_light_full_point_source":point,
            "one_light_full_NA62_linear":integrate(qlo,pion,m,pion,alpha,slope,48),
            "one_light_full_analytic_lower_point_source":full,
            "one_light_15_to_50_analytic_lower_point_source":sub,
            "three_combined_errors_upper":upper,
            "full_two_light_visible_lower":2*minimum_combined*full,
            "full_extra_equivalent_yield_ceiling":upper/(minimum_combined*full)-1,
            "subwindow_two_light_lower_if_separately_matched":2*minimum_combined*sub,
            "relative_matching_needed_two_identical_if_F_equals_one":upper/(2*full),
            "lab_equal_track_p_MeV":p,"reconstructed_mass_MeV":rec,
            "lab_angle_mrad":2000*math.asin(math.sqrt(rec**2/4-m*m)/p),
            "lattice_minus_reconstructed_s_MeV2":err,
            "lattice_photon_s_MeV2":rec**2+err,
            "bandwidth_for_this_pair_one_percent_virtuality_MeV":hi}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data = calculate()
    if parser.parse_args().check:
        old = json.loads((HERE/"independent_results.json").read_bytes())
        assert data.keys()==old.keys()
        for key,value in data.items():
            assert math.isclose(value,old[key],rel_tol=2e-10,abs_tol=0),key
        print("3684 angle integral, analytic spectral floor, lab mass reconstruction verified")
    else:
        print(json.dumps(data,indent=2,allow_nan=False))
