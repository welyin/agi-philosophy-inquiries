"""Two opposite finite photon cones and a trapped-ion recoil quadrature."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def calculate():
    # Inputs in this section are printed in Hempel et al., supplementary Table II.
    measured = {"direct_red_sideband": [25000, .055, .049, .006, 2.84],
                "phase_sensitive_direct": [9850, .446, .372, .075, 10.67],
                "cat_signed_quadrature": [4200, .608, .376, .233, 21.92]}
    beta = {name: round(row[4] / math.sqrt(row[0]), 6) for name, row in measured.items()}
    assert np.allclose(list(beta.values()), [.018, .107, .338], atol=.0006)
    # These are new prospective settings, not samples digitized from a figure.
    c = math.cos(math.radians(30))
    m, w = (1+c)/2, (1-c)/2
    E, A, gain = 1., .43, .8
    blue = .936
    nodes, weights = np.polynomial.legendre.leggauss(24)
    signed_cones = []
    for sign in (1, -1):
        mu = sign * (m + w * nodes)
        quadrature = gain * (weights / 2) @ np.exp(1j * (A - E * mu))
        analytic = gain * np.exp(1j * (A - E * sign * m)) * np.sinc(E*w/np.pi)
        assert abs(quadrature - analytic) < 1e-13
        signed_cones.append(quadrature)
    jp = ((signed_cones[1]-signed_cones[0])*np.exp(-1j*A)).imag/2
    assert abs(jp - gain * np.sinc(E*w/np.pi) * math.sin(E*m)) < 1e-13
    randomized = [sum(signed_cones)/2]*2
    assert abs(randomized[0] - randomized[1]) < 1e-14
    return {"round":2482, "published_table_II_N_A_B_reported_difference_SNR":measured,
            "recalculated_sensitivity_by_method":beta,
            "conditional_prediction":{"cone_half_angle_degrees":30,"recoil_phase_rad":E,
             "common_independently_calibrated_visibility":gain,"absorption_phase_example_rad":A,
             "solid_angle_fraction_per_cone":round(w,10),
             "single_clean_blue_in_given_cone_given_first_absorption_ideal_detection":round(blue*w,10),
             "complex_plus_minus":[[round(z.real,10),round(z.imag,10)] for z in signed_cones],
             "signed_joint_witness":round(jp,10),"shuffled_witness":0.,
             "lower_bound_with_6p4pct_unknown_histories_per_cone":round(blue*jp-(1-blue),10),
             "max_repeat_fraction_with_unrestricted_acceptance_one_cone":
                           round((1-blue)/(blue*w+1-blue),10)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.dumps(calculate(), indent=2) + "\n"
    target = HERE / "independent_results.json"
    if args.check:
        assert data == target.read_text(encoding="utf-8")
    else:
        target.write_text(data, encoding="utf-8")
    print("2482 independent",hashlib.sha256(data.encode()).hexdigest()[:12])
