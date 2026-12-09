"""Bound the one-loop Weyl response from two spacelike polarization readings."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def readings(particles, alpha, q2, pts, weights):
    # Positive Euclidean sign convention for Pi_E(Q^2)/Q^2.
    z = pts*(1-pts)
    feynman, spectral = 0., 0.
    for charge, mass in particles:
        strength = alpha * charge**2
        feynman += (2*strength/(np.pi*q2))*sum(weights*z*np.log1p(q2*z/mass**2))
        v = pts
        s_inverse = (1 - v*v)/(4*mass**2)
        kernel = (3 - v*v)*v*v/(4*mass**2)
        spectral += strength/(3*np.pi)*sum(weights*kernel/(1 + q2*s_inverse))
    assert abs(feynman-spectral) < 1e-14*max(abs(feynman), 1e-9)
    return float(feynman)


def run():
    data = json.loads((HERE/"inputs.json").read_bytes())
    alpha = data["alpha"]
    qa, qb = data["calibration_Q2_over_lightest_mass2"]
    x, w = np.polynomial.legendre.leggauss(48)
    x, w = (1+x)/2, w/2
    rows = []
    for particles in data["cases"]:
        exact = sum(alpha*q**2/(15*np.pi*m**2) for q,m in particles)
        threshold = min(4*m**2 for q,m in particles)
        a = readings(particles,alpha,qa,x,w)
        b = readings(particles,alpha,qb,x,w)
        low = (qb*a-qa*b)/(qb-qa)
        remainder = qa*qb/((threshold+qa)*(threshold+qb))
        high = low/(1-remainder)
        assert low < exact < high and a < exact < a*(1+qa/threshold)
        rows.append({"particles_charge_mass":particles, "readings_over_B":[round(a/exact,10),round(b/exact,10)],
                     "lower_upper_over_B":[round(low/exact,10),round(high/exact,10)],
                     "worst_interval_width_over_lower_ppm":round((high/low-1)*1e6,4),
                     "slope_in_inverse_light_mass_sq":float(f"{exact:.12g}")})
    slope = alpha * data["reduced_electron_compton_m"]**2/(15*np.pi)
    curvature = data["illustrative_tidal_eigenvalue_m_minus2"]
    c_w = -slope/24
    # Principal screen, n_1 - n_2 in magnitude. Recompute in a rotated frame.
    rot = np.array([[3,-4],[4,3]])/5
    tidal = rot @ np.diag([curvature,-curvature]) @ rot.T
    shifts = np.linalg.eigvalsh(4*c_w*tidal)
    diff = float(np.diff(shifts)[0])
    assert np.isclose(diff, slope*curvature/3, atol=0,rtol=1e-14)
    phase = 2*np.pi*data["illustrative_path_m"]*diff/data["illustrative_vacuum_wavelength_m"]
    return {"flat_checks":rows,"electron_B_m2":float(f"{slope:.10g}"),
            "electron_CFF_m2_in_specified_convention":float(f"{c_w:.10g}"),
            "illustrative_delta_n":float(f"{diff:.10g}"),
            "illustrative_relative_phase_radians":float(f"{phase:.10g}")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    if parser.parse_args().check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("3181 positive spectral bound, loop matching and two polarization phases checked")
    else:
        print(json.dumps(result,indent=2))
