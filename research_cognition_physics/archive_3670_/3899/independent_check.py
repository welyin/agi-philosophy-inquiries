"""Published on/off held-out temperatures and signed spectral controls."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def temperature_holdout(data):
    baseline = np.array(data["noise_off_mK"])
    baseline_width = np.array(data["noise_off_quoted_width_mK"])
    heated = np.array(data["axis_aligned_noise_on_mK"])
    heated_width = np.array(data["noise_on_quoted_width_mK"])
    enhancement = heated / baseline
    axial_excess = enhancement - 1
    scalar_prediction = baseline * (1 + data["cross_spectrum_model_beta_approx"] ** 2)
    # This is a rectangular sensitivity check, without a probability model.
    lower = (heated - heated_width) / (baseline + baseline_width)
    upper = (heated + heated_width) / (baseline - baseline_width)
    assert lower[0] > upper[1]
    min_slack = (enhancement.max() - enhancement.min()) / (enhancement.max() + enhancement.min())
    box_slack = (lower[0] - upper[1]) / (lower[0] + upper[1])
    # Normalize each inferred force PSD to that axis's source-off force PSD.
    # White shared generator, diagonal response, stable command projection.
    column = np.sqrt(axial_excess / 2)
    excess = np.outer(column, column)
    total = np.eye(2) + excess
    coefficient = excess[0, 1] / np.sqrt(total.diagonal().prod())
    independent_generator = np.diag(excess.diagonal())
    assert np.allclose(excess.diagonal(), independent_generator.diagonal())
    assert np.linalg.matrix_rank(excess) == 1
    assert np.linalg.matrix_rank(independent_generator) == 2
    return {
        "axis_enhancement": enhancement.tolist(),
        "effective_beta_per_axis": np.sqrt(axial_excess).tolist(),
        "beta_1p4_predictions_mK": scalar_prediction.tolist(),
        "heldout_measured_minus_prediction_mK": (heated - scalar_prediction).tolist(),
        "predict_y_on_from_x_ratio_mK": float(baseline[1] * enhancement[0]),
        "observed_y_minus_x_calibrated_prediction_mK": float(heated[1] - baseline[1] * enhancement[0]),
        "enhancement_quoted_boxes_low_high": np.column_stack((lower, upper)).tolist(),
        "minimax_relative_model_slack": float(min_slack),
        "minimax_slack_after_one_quoted_box_each": float(box_slack),
        "conditional_half_projection_temperature_mK": (baseline * total.diagonal()).tolist(),
        "conditional_normalized_force_covariance_plus45": total.tolist(),
        "conditional_added_cross_amplitude_plus45": float(excess[0, 1]),
        "conditional_all_force_corr_plus45_minus45_independent": [float(coefficient), -float(coefficient), 0.0]
    }


def outer(x):
    return np.outer(x, x.conj())


def signed_controls(data):
    prior = (HERE / data["frozen_input"]).read_bytes()
    assert hashlib.sha256(prior).hexdigest() == data["frozen_input_sha256"]
    matrix = np.asarray(json.loads(prior)["measured_cross_imaging_rows_readout_cols_excited_mode"])
    x, y = matrix[:, 0], matrix[:, 1]
    plus = outer((x + y) / np.sqrt(2))
    minus = outer((x - y) / np.sqrt(2))
    assert np.allclose(plus + minus, outer(x) + outer(y))
    assert np.allclose(plus - minus, np.outer(x, y) + np.outer(y, x))
    # General frequency-dependent, phase-lagged ports on a common noisy background.
    h = matrix.astype(complex)
    h[:, 0] += np.array([0.1j, -0.3j, 0.03j])
    h[:, 1] += np.array([0.15j, 0.09j, 0.13j])
    baseline = np.eye(3) + 0.3 * outer(h[:, 2])
    hx, hy = h[:, 0], h[:, 1]
    observed_plus = baseline + outer((hx + hy) / np.sqrt(2))
    observed_minus = baseline + outer((hx - hy) / np.sqrt(2))
    assert np.allclose(observed_plus + observed_minus, 2 * baseline + outer(hx) + outer(hy))
    assert np.allclose(observed_plus - observed_minus, np.outer(hx, hy.conj()) + np.outer(hy, hx.conj()))
    return {
        "proposed_wang_matched_mechanical_input": {
            "axis_order": ["x", "y", "z"],
            "plus_added_auto_psds": plus.diagonal().tolist(),
            "minus_added_auto_psds": minus.diagonal().tolist(),
            "plus_minus_auto_difference": (plus - minus).diagonal().tolist(),
            "plus_minus_full_difference": (plus - minus).tolist()
        }
    }


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
    result = {"gosling": temperature_holdout(data["gosling"]), "wang": signed_controls(data["wang"])}
    # Round the last floating digits for deterministic serialization across the two NumPy runtimes.
    canonical = json.loads(json.dumps(result), parse_float=lambda value: round(float(value), 11))
    out = HERE / "independent_results.json"
    if args.write:
        out.write_text(json.dumps(canonical, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        assert canonical == json.loads(out.read_text(encoding="utf-8")), "stored numerical results differ"
    print("3899 independent signed controls and temperature holdout OK")


if __name__ == "__main__":
    main()
