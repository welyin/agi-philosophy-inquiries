"""Connect source-weighted, outcome-sorted gravity readings to the reciprocal heat channel."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def gradient_kernel(radius, baseline):
    assert radius > baseline / 2
    return 2 * radius / (radius**2 - (baseline / 2)**2)**2


def three_source_case(config, kernel_far):
    responses = np.array([1, (1 + kernel_far) / 2, kernel_far])
    measurement = np.array([np.ones(3), responses])
    perturbation = config["split_displacement"] * np.array([1, -2, 1])
    reference = np.array(config["midpoint_forward_by_source"])
    preparations = np.array([reference + perturbation, reference - perturbation])
    observations = preparations @ measurement.T
    assert np.allclose(observations[0], observations[1])
    cases = {}
    for name in ("thermal_odds_aligned", "thermal_odds_off_line"):
        odds = np.array(config[name])
        reverse = preparations @ odds
        # A uniform public selector chooses a single, initially Gibbs, two-level donor.
        # Every branch rate is produced by an energy-conserving partial exchange.
        swap_probabilities = preparations * (3 * (1 + odds))
        assert np.min(swap_probabilities) > 0 and np.max(swap_probabilities) <= 1
        same_target = np.isclose(reverse[0], reverse[1])
        assert same_target == (name == "thermal_odds_aligned")
        cases[name] = {"two_reverse_probabilities": reverse.tolist(),
                       "conditional_swap_probabilities": swap_probabilities.tolist()}
    return {"source_rows": measurement.tolist(), "forward_settings": preparations.tolist(),
            "common_count_and_geometry": observations[0].tolist(), **cases}


def calculate(spec):
    folder = HERE.parent / "1935"
    old = runpy.run_path(str(folder / "check.py"))
    heat = json.loads((folder / "inputs.json").read_bytes())
    probs = [heat["probability_excited_A"], heat["probability_excited_B"]]
    odds = np.array([(1 - p) / p for p in probs])
    geometry = spec["geometry"]
    baseline = geometry["baseline_m"]
    radius = np.array(geometry["source_positions_m"])
    kernels = np.array([gradient_kernel(r, baseline) for r in radius])
    by_endpoints = ((radius-baseline/2)**-2 - (radius+baseline/2)**-2) / baseline
    assert np.allclose(kernels, by_endpoints)
    sensor = kernels / kernels[0]
    rows = np.array([np.ones(2), sensor])
    a, b = np.linalg.solve(rows.T, odds)
    result = {"finite_baseline_kernel_m-3": kernels.tolist(), "normalized_kernel": sensor.tolist(),
              "total_and_geometry_coefficients": [a, b]}
    X, Y, Z, identity = [old[key] for key in ("X", "Y", "Z", "I")]
    bell = np.array([1, 0, 0, 1]) / math.sqrt(2)
    base = old["old_transfer"]()
    outputs = {}
    for level in (0, 0.5):
        first = old["gate"](Z, 2, math.pi/3, level)
        second = old["gate"](Y, 3, math.pi/4, level)
        coupled = second @ first
        forward = old["blocks"](coupled, base, probs, False)
        reverse = old["blocks"](coupled.conj().T, base, probs, True)
        jf = [old["choi"](forward[key]) for key in ("A", "B")]
        measured_maps = [sum(jf), sum(k*j for k, j in zip(sensor, jf))]
        predicted = old["transposed_swap"](a*measured_maps[0] + b*measured_maps[1])
        actual = sum(old["choi"](v) for v in reverse.values())
        assert np.linalg.norm(predicted - actual) < 2e-13
        test_state, test_read = (identity+X)/2, (identity+Y)/2
        by_payer = np.array([old["measure"](ks, test_state, test_read) for ks in forward.values()])
        coarse, tide = rows @ by_payer
        reverse_hit = sum(old["measure"](ks, test_read, test_state) for ks in reverse.values())
        assert abs(a*coarse + b*tide - reverse_hit) < 1e-13
        # S J^T S fixes both the identity and the real, maximally entangled projector.
        bell_forward = np.array([(bell @ j @ bell).real/2 for j in jf])
        success_forward = np.array([np.trace(j).real/2 for j in jf])
        bell_reverse = float(odds @ bell_forward)
        success_reverse = float(odds @ success_forward)
        assert abs(bell_reverse - (bell @ actual @ bell).real/2) < 1e-14
        assert abs(success_reverse - np.trace(actual).real/2) < 1e-14
        outputs[str(level)] = {
            "X_to_Y_total_and_geometry": [coarse, tide],
            "direct_reverse_Y_to_X_per_attempt": reverse_hit,
            "Bell_hit_total_and_geometry": (rows @ bell_forward).tolist(),
            "any_partner_outcome_total_and_geometry": (rows @ success_forward).tolist(),
            "reverse_Bell_joint_and_success": [bell_reverse, success_reverse],
            "reverse_Bell_given_success": bell_reverse / success_reverse}
    result["joint_reads_by_complement"] = outputs
    units = spec["SI_example"]
    energy = units["h_J_s"] * units["frequency_Hz"]
    full_scale = units["G_m3_kg_s2"] * energy / units["c_m_s"]**2 * kernels[0]
    eps = spec["scaled_error_example"]
    result["example_error_budget"] = {
        "reverse_residual_radius": abs(a)*eps["frequency_of_joint_success"]
        + abs(b)*eps["normalized_gradient"] + eps["independent_reverse_count"],
        "SI_energy_per_click_J": energy, "full_scale_per_donor_s-2": full_scale,
        "Y_postselected_gradient_per_original_trial_s-2":
            full_scale * outputs["0"]["X_to_Y_total_and_geometry"][1],
        "original_trials_needed_for_stated_tolerance_at_fixed_geometry":
            units["illustrative_total_gradient_tolerance_s-2"] / (full_scale*eps["normalized_gradient"])}
    result["three_donor_witness"] = three_source_case(spec["three_source_witness"], sensor[1])
    return result


def rounded(item):
    if isinstance(item, dict):
        return {key: rounded(value) for key, value in item.items()}
    if isinstance(item, list):
        return [rounded(value) for value in item]
    if isinstance(item, (float, np.floating)):
        return float(f"{item:.11g}")
    return item


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(calculate(json.loads((HERE / "inputs.json").read_bytes())))
    wire = json.dumps(result, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        assert result == json.loads((HERE / "results.json").read_bytes())
        print("1937 joint tide and thermal return", hashlib.sha256(wire.encode()).hexdigest()[:12])
    else:
        print(wire, end="")
