"""Rebuild the published single-arm and helicity contrasts, then test two channels."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])
KET = np.array([1., 0., 0., 1.]) / math.sqrt(2)
BELL = np.outer(KET, KET)


def asymmetries(left, right, linear):
    odd = (left[0] - right[0]) / 2
    even = (left[0] + right[0]) / 2
    error = math.hypot(left[1], right[1]) / 2
    return {
        "measurements_percent_left_right_linear": [left, right, linear],
        "odd_half_difference_percent": odd,
        "even_half_sum_percent": even,
        "even_or_odd_stat_error_separate_runs": error,
        "linear_minus_even_percent": linear[0] - even,
        "linear_minus_even_stat_error_separate_runs": math.hypot(error, linear[1]),
    }


def channel_comparison(a):
    outputs = {}
    root = [math.sqrt((1+a)/2) * I, math.sqrt((1-a)/2) * X]
    projectors = [(I+Z)/2, (I-Z)/2]
    for name, kraus in (("coherent_x_axis", root),
                        ("read_helicity", [k @ p for k in root for p in projectors])):
        assert np.allclose(sum(k.T @ k for k in kraus), I)
        def act(op):
            return sum(k @ op @ k.T for k in kraus)
        state = sum(np.kron(I, k) @ BELL @ np.kron(I, k).T for k in kraus)
        partial_transpose = state.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
        outputs[name] = {
            "Txx": float(np.trace(X @ act(X))/2),
            "Tzz": float(np.trace(Z @ act(Z))/2),
            "X_input_Z_expectation": float(np.trace(Z @ act((I+X)/2))),
            "Bell_overlap": float(KET @ state @ KET),
            "negative_eigenvalue_weight_of_partial_transpose":
                float(-sum(min(0., x) for x in np.linalg.eigvalsh(partial_transpose))),
        }
    return outputs


def compute():
    high = [-3, 74, 70, 100, 49]
    low = [1669, 5612, 5425, 5752, 2524]
    a = .73
    t_low = a - .15 - .19
    mass_ratio = .01
    # Difference of input rotation weights (photon helicity) and all spin-operator weights.
    modular_gaps = [(2-w) % 4 for w in (-1, 0, 1)]
    assert all(modular_gaps)
    rotate_quarter = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    assert np.allclose((np.eye(3)+rotate_quarter).T @ (np.eye(3)+rotate_quarter),
                       np.diag([2., 2., 4.]))
    examples = channel_comparison(a)
    assert math.isclose(examples["coherent_x_axis"]["Tzz"], examples["read_helicity"]["Tzz"])
    assert math.isclose(examples["coherent_x_axis"]["negative_eigenvalue_weight_of_partial_transpose"], a/2)
    assert examples["read_helicity"]["negative_eigenvalue_weight_of_partial_transpose"] < 1e-14
    positive = asymmetries((.60, .25), (-1.18, .27), (-.02, .25))
    negative = asymmetries((.78, .27), (-.97, .27), (-.23, .27))
    return {
        "E144_table10_background_subtracted_single_arm_tracks": {
            "above_30GeV": high, "between_26_and_29GeV": low,
            "pooled_track_ratio": sum(high)/sum(low),
            "nuclear_converter_thickness_micrometres": 50,
        },
        "two_amplitudes_conditional_extremes_relative_to_cascade": {
            "assumed_accepted_squared_norm_ratio": mass_ratio,
            "min": (1-math.sqrt(mass_ratio))**2,
            "max": (1+math.sqrt(mass_ratio))**2,
        },
        "KEK_selected_beams_not_joint_events": {
            "positron": positive, "electron": negative,
            "difference_of_odd_percent": positive["odd_half_difference_percent"]-negative["odd_half_difference_percent"],
            "stat_error_of_difference_if_separate_runs": math.hypot(
                positive["even_or_odd_stat_error_separate_runs"],
                negative["even_or_odd_stat_error_separate_runs"]),
            "selected_positrons_per_backscattered_photon_approx": 2e4/2e7,
        },
        "same_longitudinal_menu_channel_examples": examples,
        "new_complementary_input_test": {
            "conditional_Tzz_benchmark": a, "strict_Txx_threshold_if_adopted": 1-a,
            "threshold_if_both_error_allowances_subtracted": 1-t_low,
            "quarter_turn_defect_min_to_enable_central_threshold": (1-a)/math.sqrt(2),
            "quarter_turn_defect_min_to_enable_wider_threshold": (1-t_low)/math.sqrt(2),
            "mod_four_mismatch_for_input_plus_two": modular_gaps,
        }
    }


def round_tree(value):
    if isinstance(value, dict):
        return {k: round_tree(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [round_tree(x) for x in value]
    if isinstance(value, float):
        return round(value, 12) if abs(value) > 1e-13 else 0.
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    data = round_tree(compute())
    wire = json.dumps(data, indent=2) + "\n"
    path = HERE / "independent_results.json"
    if check:
        assert json.loads(path.read_bytes()) == data
    else:
        path.write_text(wire, encoding="utf-8")
    print("1969 independent", hashlib.sha256(wire.encode()).hexdigest()[:12])
