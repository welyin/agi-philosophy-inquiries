"""Tl-205: exact subfamily ambiguity and a model-dependent three-bin holdout."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def calculate():
    # Sidhu et al., main result and supplemental Eqs. (4)-(7),(9)-(12).
    m_e_keV = 510.99895
    binding_keV, bound_q_keV = 101.336, 31.1
    mass_gap_keV, excitation_keV = 50.6, 2.329
    wb = 1+(bound_q_keV-binding_keV)/m_e_keV
    wn = 1-(mass_gap_keV+excitation_keV)/m_e_keV
    ck = 0.0076
    def factors(v,w):
        k_bound = (v+(wb-1)*w/3)**2
        zeta = v+wn*w/3
        # Display three arbitrary coefficients; the test subfamilies eliminate
        # this entire Coulomb-dependent term, so none is an atomic-data input.
        nu = [zeta*zeta+w*w/9+2*muz*zeta*w/3 for muz in [-.45,0,.75]]
        assert np.ptp(nu) < 1e-13
        return k_bound, nu[0]
    w_second = 3*math.sqrt(ck)/(wb-1-wn)
    models = [(math.sqrt(ck),0.),(-wn*w_second/3,w_second)]
    rates = [factors(*model) for model in models]
    assert np.allclose([row[0] for row in rates],ck)
    fitted = np.array([7.6+.14,.56,.027])*1e-3
    offsets = np.array([0.,4.,8.])
    design = np.column_stack([np.ones(3),offsets,offsets**2])
    nu = design@fitted
    contrast = np.array([1.,-2.,1.])
    assert np.allclose(contrast@design,[0,0,32])
    curvature = contrast@nu
    # Equal expected tagged counts in separately normalized exposures.
    event_target = math.ceil(9*np.sum((contrast*nu)**2)/curvature**2)
    assert np.min(nu)>0 and event_target>0
    return {
        "source": "https://doi.org/10.1103/PhysRevLett.133.232701",
        "same_campaign_stellar_analysis": "https://doi.org/10.1038/s41586-024-08130-4",
        "bound_W0": round(wb,10),
        "capture_W0_for_first_excited_state": round(wn,10),
        "rank_zero_only_parameter_counterexamples_V_w": np.round(models,10).tolist(),
        "matched_bound_shape_factors": [round(row[0],10) for row in rates],
        "different_capture_shape_factors": [round(row[1],10) for row in rates],
        "ratio_second_over_first": round(rates[1][1]/rates[0][1],10),
        "hypothetical_true_neutrino_energies_MeV": [0.284,4.284,8.284],
        "predicted_exclusive_shape_factors": np.round(nu,10).tolist(),
        "second_difference_from_published_shell_curvature": round(curvature,10),
        "width_from_published_curvature_coefficient_only": round(.008e-3*32,10),
        "stat_only_three_standard_deviations_min_equal_expected_counts_each": event_target,
        "already_measured_neutral_Tl_triple_capture_rates": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(),indent=2)+"\n").encode()
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=data:
            raise SystemExit("Stored output differs")
    else:
        with path.open("xb") as out:
            out.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
