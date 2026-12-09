"""Transfer a published mass-source phase calibration without consulting the three new phase values."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent


def verified_path(obj, member, digest):
    path = HERE / obj[member]
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != obj[digest]:
        raise ValueError(f"Frozen reference changed: {path.name}")
    return path


def group(rows, height):
    used = [row for row in rows if row[0] == height]
    errors = np.asarray([row[3] for row in used])
    weights = errors**-2 / np.sum(errors**-2)
    return {"height_m": height, "runs": len(used), "mean_rad": float(weights @ [row[2] for row in used]),
            "box_rad": float(weights @ errors), "sd_if_independent_rad": float(np.linalg.norm(weights * errors))}


def calibrate(earlier, design):
    raw = json.loads(verified_path(earlier, "relative_input", "inputs_sha256_LF").read_text(encoding="utf-8"))
    prog = verified_path(earlier, "relative_program", "program_sha256_LF")
    spec = importlib.util.spec_from_file_location("frozen2064_phase", prog)
    previous = importlib.util.module_from_spec(spec)
    flag = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(previous)
    finally:
        sys.dont_write_bytecode = flag
    geo, const = raw["source_SI"], raw["nominal_SI"]

    def phase(height, fine=False):
        nt, nz = (112, 20) if fine else (80, 14)
        return float(previous.phase(height, geo, const, nt, nz)[0])

    heights = sorted({row[0] for row in raw["rows"]})
    high = group(raw["rows"], heights[-1])
    zero = high["mean_rad"] - phase(high["height_m"])
    gain = high["mean_rad"] / phase(high["height_m"])
    target = design["prescribed_height_m"]
    profile = phase(target)
    controls = []
    for height in (heights[-2], heights[-3]):
        obs = group(raw["rows"], height)
        estimate = phase(height) + zero
        controls.append({**obs, "estimate_rad": estimate, "measured_minus_estimate_rad": obs["mean_rad"] - estimate})

    # Each mass element's axial potential has |V''| <= 2 G dm / inner_radius^3.
    # Four paths, two halves. This bounds the interpolation error B h^2/8 on every grid interval.
    upper_d2 = (16 * geo["T"] * const["mass_Rb87"] / const["hbar"]
                * const["G"] * geo["mass"] / geo["inner_radius"]**3)
    bands = []
    for half_width in design["axial_registration_scenarios_m"]:
        count = math.ceil(2 * half_width / design["nominal_max_grid_spacing_m"])
        xs = np.linspace(target - half_width, target + half_width, count + 1)
        coarse = np.asarray([phase(x) for x in xs])
        values = np.asarray([phase(x, fine=True) for x in xs]) + zero
        mesh = upper_d2 * (2 * half_width / count)**2 / 8
        convergence = float(np.max(abs(values - zero - coarse)))
        assert convergence < 2e-9
        lo = float(values.min() - mesh)
        hi = float(values.max() + mesh)
        bands.append({"half_width_m": half_width, "interpolation_error_bound_rad": mesh,
                      "max_quadrature_change_rad": convergence, "nominal_phase_range_rad": [lo, hi],
                      "including_anchor_one_marginal_box_rad": [lo - high["box_rad"], hi + high["box_rad"]]})
    return {"2022_high_anchor": high, "2022_controls": controls, "nominal_target_m": target,
            "calibrated_additive_zero_rad": zero, "raw_plate_prediction_rad": profile,
            "fixed_prediction_rad": profile + zero, "gain_only_model_prediction_rad": profile * gain,
            "position_sensitivity": bands}


def compare(prediction, subsequent):
    data = json.loads(verified_path(subsequent, "relative_input", "inputs_sha256_LF").read_text(encoding="utf-8"))
    obs = data["data_phase_rad"]
    p = data["p_upper"]
    assert p == [0.25, 0.5, 0.75]
    pred = prediction["fixed_prediction_rad"]
    half_digit = subsequent["published_central_value_half_digit_rad"]
    lo, hi = prediction["position_sensitivity"][-1]["including_anchor_one_marginal_box_rad"]
    distance = [max(0., lo - (y + half_digit), (y - half_digit) - hi) for y in obs]
    balanced = prediction["2022_controls"][0]["mean_rad"]
    high = prediction["2022_high_anchor"]
    low_x = prediction["nominal_target_m"]
    # The next test may use 2023 contrasts, after the unaltered blind estimate has been checked.
    contrasts = [y - obs[1] for y in obs]
    height_lever = (high["height_m"] - low_x) * (p[2] - p[1])
    return {"p_upper": p, "printed_values_rad": obs, "observed_minus_frozen_prediction_rad": [y - pred for y in obs],
            "residual_to_no_additive_transfer_rad": [y - prediction["raw_plate_prediction_rad"] for y in obs],
            "minimum_distance_after_rounding_and_largest_axial_and_anchor_box_rad": distance,
            "possible_shared_control": {"old_low_height_rad": balanced, "old_rounded_rad": round(balanced, 2),
                                        "printed_new_center_rad": obs[1]},
            "later_interaction_test_only": {
                "low_height_probability_contrasts_rad": contrasts,
                "conditional_high_height_additive_predictions_rad": [high["mean_rad"] + shift for shift in contrasts],
                "minimum_common_prediction_error_across_endpoints_after_rounding_rad": max(0., (max(obs) - min(obs)) / 2 - half_digit),
                "interaction_lever_m": height_lever,
                "interaction_rad_per_m_for_a_30_mrad_high_cell_shift": 0.030 / height_lever}}


def equal(a, b):
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(equal(a[k], v) for k, v in b.items())
    if isinstance(b, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-12)
    return a == b


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.add_mutually_exclusive_group()
    args.add_argument("--write", action="store_true")
    args.add_argument("--check", action="store_true")
    mode = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    prediction = calibrate(inputs["earlier_measurements"], inputs["prediction_geometry"])
    data = {"round": inputs["round"], "prior_only": prediction, "cross_check": compare(prediction, inputs["subsequent_comparison"])}
    target = HERE / "results.json"
    if mode.write:
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    else:
        assert equal(json.loads(target.read_text(encoding="utf-8")), data)
        print("3911 main OK")
