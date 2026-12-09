"""Independent contact, upstream-noise and source-power diagnostics."""
import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

RESULT = Path(__file__).with_name("independent_results.json")


def fixed_point(nu):
    return 2 * (1 - nu) / (2 - nu)


def splitter(forward, return_fraction):
    # Energy-independent rotation of three equal-energy channels.
    a, b = math.sqrt(forward), math.sqrt(1 - forward)
    c, d = math.sqrt(return_fraction), math.sqrt(1 - return_fraction)
    rotation = np.array([[1, 0, 0], [0, c, -d], [0, d, c]])
    unitary = rotation @ np.array([[a, -b, 0], [b, a, 0], [0, 0, 1]])
    np.testing.assert_allclose(unitary.T @ unitary, np.eye(3), atol=1e-14)
    weights = unitary[:, 0] ** 2
    np.testing.assert_allclose(weights.sum(), 1.0)
    return {"excess_heat_fractions_forward_return_bath": np.round(weights, 10).tolist(),
            "net_hot_source_power_over_injection": round(float(1 - weights[1]), 10)}


def calculate():
    k_cal = 1.00
    a23, a35 = fixed_point(Fraction(2, 3)), fixed_point(Fraction(3, 5))
    scale = (2 - k_cal) / float(2 * a23)
    k_test = 3 - 2 * scale * float(a35)
    data = {"round": 3148, "author_reference": "https://doi.org/10.1038/s41467-022-28009-0",
            "GaAs_reported_device_A_length_um": [30, 120, 210],
            "fitted_noise_decay_length_um": 200,
            "noise_ratios_to_30um_calculated_from_fit": [round(math.exp(-delta / 200), 10) for delta in (0, 90, 180)],
            "GaAs_reported_in_B_max_length_um_and_maximum_drop_pct": [315, 85],
            "GaAs_contact_noise_multipliers_in_the_analysis": [0.75, 0.7],
            "reported_branches": ["2/3", "3/5"],
            "reported_corrected_kappa_in_quanta": [1.00, 1.45],
            "reported_kappa_fit_errors": [0.03, 0.03],
            "reported_if_classical_noise_thermometry_used": [1.5, 2.5],
            "inferred_contact_cross_terms": [0.5, (3 - 1.45) / 2],
            "common_fixed_point_scale_from_two_thirds": scale,
            "three_fifths_holdout_kappa": k_test,
            "measured_minus_holdout": 1.45 - k_test,
            "two_port_discrimination_example": {}}
    # A distinct model example: in linear response the calibrated noise ratio tracks forward heat.
    fwd = math.exp(-180 / 200)
    for r in [0, 0.5, 1]:
        data["two_port_discrimination_example"][str(r)] = splitter(fwd, r)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = calculate()
    if args.check:
        assert json.loads(RESULT.read_text(encoding="utf-8")) == data
        print("3148 independent check OK")
    else:
        RESULT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

