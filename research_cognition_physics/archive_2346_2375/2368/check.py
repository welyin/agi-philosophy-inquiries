"""One-event endpoint and a polarity-resolved double-pixel holdout."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np


HERE = Path(__file__).resolve().parent


def sig(value):
    return float(f"{value:.12g}")


def positive_tail(z):
    return math.erfc(z / math.sqrt(2)) / 2


def no_failure_trials(limit, alpha):
    return math.ceil(math.log(alpha) / math.log1p(-limit))


def calculate():
    spec = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    trap, echo, design = spec["trap"], spec["echo"], spec["design_only"]
    q, fwhm = trap["Q_eV"], echo["effective_FWHM_eV"]
    low, high = echo["window_eV"]
    n, k = echo["nominal_spectrum_count"], echo["window_observed_count"]
    c_fwhm = math.sqrt(8 * math.log(2))
    sigma = fwhm / c_fwhm
    def firewall(qmax, sd):
        z = (low - qmax) / sd
        tail = positive_tail(z)
        return {"z": sig(z), "upper_per_single": sig(tail),
                "upper_expected_per_nominal_sample": sig(n*tail)}
    stress = design["stress_reported_uncertainties"]
    needed = k / n
    z_needed = -NormalDist().inv_cdf(needed)
    assert abs(positive_tail(z_needed) - needed) < 1e-19
    # Whole-line digitization examples; disjoint rare satellites never change core half-height.
    e_line = echo["new_calibration_MI_eV"]
    sat_low, sat_high = design["calibration_satellite_shifts_eV"]
    assert 0 < e_line + sat_low < low < e_line + sat_high < high
    # Any matched live time at the same total activity. The reported dataset
    # has no such tabulation; verify the holdout over unrelated coefficients.
    def row(u):
        return np.array([1., 1., (1+u*u)/2])
    design_rows = np.stack(([1., 0., 0.], row(0.), row(1.)))
    coefficients = np.array(list(design["example_rates_per_common_live_time"].values()))
    rates = design_rows @ coefficients
    u = design["relative_activity_for_equal_sum"]
    weights = np.linalg.solve(design_rows.T, row(u))
    assert np.allclose(weights, [0, 1-u*u, u*u])
    assert np.allclose(np.linalg.solve(design_rows, rates), coefficients)
    for cs in ([.2, 5., 1.], [0., 0., 1.], [17., 0., 0.], coefficients):
        assert np.isclose(row(u) @ cs, weights @ design_rows @ cs)
    alpha = 1 - design["confidence"]
    # Expected count at most 0.05 suffices by Markov to rule one out at 95%.
    return {
        "nominal_gaussian_envelope": firewall(q, sigma),
        "stress_fixed_inputs": firewall(q+stress*trap["u_eV"],
                                      (fwhm+stress*echo["u_FWHM_eV"])/c_fwhm),
        "80_mean_floor_on_response_or_endpoint_if_all_singles": {
            "tail_fraction_per_nominal_pulse": sig(needed),
            "required_z": sig(z_needed),
            "necessary_FWHM_at_zero_offset_eV": sig(c_fwhm*(low-q)/z_needed),
            "necessary_upward_offset_at_nominal_FWHM_eV": sig(low-q-sigma*z_needed)
        },
        "response_calibration": {
            "zero_tail_controls_to_exclude_80_per_N_at_95pct": no_failure_trials(needed, alpha),
            "zero_tail_controls_to_exclude_one_per_N_at_95pct": no_failure_trials(1/n, alpha),
            "MI_satellite_example_registered_eV": [sig(e_line+sat_low), sig(e_line+sat_high)]
        },
        "same_run_fit_accounting_not_independent": {
            "constant_background_expected_from_rounded_fit": sig((high-low)*echo["effective_pixel_days_approx"]*echo["same_data_fit_background_per_eV_pixel_day"]),
            "all_80_per_eV_per_pixel_day": sig(k/((high-low)*echo["effective_pixel_days_approx"]))
        },
        "equal_total_activity_test_design_only": {
            "blank_balanced_one_side_design_rank": int(np.linalg.matrix_rank(design_rows)),
            "three_to_one_weights_blank_balanced_one_side": [sig(x) for x in weights],
            "teaching_counts_blank_balanced_one_side": rates.tolist(),
            "teaching_expected_three_to_one": sig(row(u) @ coefficients),
            "merged_same_two_MI_nominal_eV": sig(2*e_line),
            "merged_opposite_two_MI_nominal_eV": 0.0
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = (json.dumps(calculate(), indent=2, ensure_ascii=False) + "\n").encode()
    path = HERE / "results.json"
    if args.check:
        if path.read_bytes() != output:
            raise SystemExit("Stored results differ")
    else:
        with path.open("xb") as file:
            file.write(output)
    print(hashlib.sha256(output).hexdigest()[:12])
