"""Ratio drifts per year. Mass parameter throughout is mp/me."""
import argparse
import json
from pathlib import Path

import numpy as np


def calculate():
    # Baseline leading sensitivities for the four parameters a,m,c,r.
    design = np.array([[-6.95, 0, 0, 0], [-.49, 0, -1, 1],
                       [-2.83, 1, -1, 0], [-2.83, .5, -1, 0]])
    obs = np.array([-6.8e-18, -1.39e-16, -3.2e-15, 1.9e-14])
    widths = np.array([7.5e-18, .91e-16, 6.3e-15, np.hypot(.12, 2.7)*1e-14])
    inverse = np.linalg.inv(design)
    state = inverse @ obs
    null = [0, 1, 1, 1]
    assert np.allclose(design[:3] @ null, 0)
    assert abs((design @ null)[3] + .5) < 1e-14
    def get(row):
        weights = np.array(row) @ inverse
        return [float(weights @ obs), float(np.linalg.norm(weights * widths))]

    # Empty space input sensitivities from the reported KRb potential curves.
    krb_K = 9.45e12 / 634.96e6
    width_K = .04e12 / 634.96e6
    krb = np.array([-2.83, 1 + krb_K, -1., 0])
    source_weights = krb @ inverse
    assert np.allclose(source_weights, [0, 0, 1+2*krb_K, -2*krb_K])
    prediction, pred_width = get(krb)
    krb_observed = -.44e-10
    krb_width = np.hypot(1.47, .24)*1e-10
    # Propagate independent calibration widths, and show sensitivity to the
    # uncertain scale as a separate first-order effect, counted once.
    scale_width = abs(state[1]) * width_K
    combined = np.linalg.norm([pred_width, scale_width, krb_width])
    extended = np.column_stack((np.vstack((design, krb)), np.zeros((5, 2))))
    extended[3, 4] = -.5
    extended[4, 5] = krb_K
    assert np.allclose(extended @ [0, 1, 1, 1, -1, -1], 0)
    return {
        "order_of_parameters": ["alpha", "mp/me", "gCs", "gRb"],
        "observable_order": ["Yb_E3/E2", "Rb/Cs", "H_1S-2S/Cs", "SF6/Cs"],
        "input_ratio_drifts_and_working_width_per_year": list(map(list, zip(obs, widths))),
        "separate_SF6_widths_stat_sys_per_year": [.12e-14, 2.7e-14],
        "H_raw_difference_Hz_and_width_44_months": [-29, 57],
        "sensitivity_matrix": design.tolist(),
        "ranks": [int(np.linalg.matrix_rank(design[:i])) for i in [1,2,3,4]],
        "null_vector_up_to_third_row": null,
        "nuclear_gRb_over_gCs_drift_and_width": get([0,0,-1,1]),
        "mu_drift_and_width": get([0,1,0,0]),
        "H_over_Cs_raw_consistency_per_year": -29 / (44/12) / 2.466061413e15,
        "KRb": {
            "reference_frequency_Hz": 634.96e6,
            "scale_THz_per_ln_me_over_mp_and_width": [-9.45,.04],
            "sensitivity_to_mp_over_me_in_Rydberg_units": krb_K,
            "predicted_KRb_over_Cs_and_propagated_stat_sys_width": [prediction,pred_width],
            "sensitivity_scale_additional_width_first_order": scale_width,
            "observed_KRb_over_Cs_and_reported_stat_sys": [krb_observed,1.47e-10,.24e-10],
            "residual_in_working_widths": (krb_observed - prediction) / combined},
        "ranks_after_free_nuclear_mass_ratios": [int(np.linalg.matrix_rank(extended)),6],
        "null_vector_including_MSF_over_mp_and_MKRb_over_mp": [0,1,1,1,-1,-1]
    }


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return float(f"{value:.12g}") if isinstance(value, (float, np.floating)) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = clean(calculate())
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert values == json.loads(path.read_text(encoding="utf-8"))
        print("3253 independent verified")
    else:
        path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
