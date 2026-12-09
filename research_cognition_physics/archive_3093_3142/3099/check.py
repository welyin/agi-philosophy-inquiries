"""Finite reaction partitions and a held-out conservation check for an additive photon source."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def run(cfg):
    count = cfg["bins_in_parent_energy"]
    values = np.arange(1, count // 2)
    bins = {}
    for photons in [3, 5]:
        bins[photons] = [k for k in itertools.combinations_with_replacement(values.tolist(), photons)
                         if sum(k) == count]
    groups = bins[3] + bins[5]
    matrix = np.array([[config.count(v) for v in values] for config in groups], dtype=float)
    holdout = groups.index(tuple(cfg["withheld_photon_energy_bins"]))
    # Select nine distinct calibration rows by orthogonal residual norm; never use the held-out row.
    candidates = np.delete(np.arange(len(groups)), holdout)
    residuals = matrix[candidates].copy()
    selected = []
    for _ in values:
        lengths = np.linalg.norm(residuals, axis=1)
        pick = int(np.argmax(lengths))
        assert lengths[pick] > 1e-8
        selected.append(int(candidates[pick]))
        direction = residuals[pick] / lengths[pick]
        residuals -= np.outer(residuals @ direction, direction)
    design = matrix[selected]
    response = np.linalg.solve(design, np.ones(len(values)) * cfg["normalized_parent_response"])
    multipliers = np.linalg.solve(design.T, matrix[holdout])
    assert np.allclose(response, values / count) and holdout not in selected
    assert np.allclose(matrix @ response, np.ones(len(groups)))
    ratio = cfg["annihilation_hard_channel_rate_ratio"]
    b = ratio / (1 + ratio)
    q_least_squares = (2 + 2 * b) / (4 + 12 * b)
    rms = math.sqrt((1 - b) * (1 - 2*q_least_squares)**2 + b * (1 - 4*q_least_squares)**2)
    assert math.isclose(rms, math.sqrt(b*(1-b)/(1+3*b)))
    return {"number_of_distinct_three_and_five_partitions": list(map(len, bins.values())),
            "matrix_rank_with_five_photon_data_only": int(np.linalg.matrix_rank(matrix[len(bins[3]):])),
            "joint_rank": int(np.linalg.matrix_rank(matrix)), "calibration_rows": [list(groups[i]) for i in selected],
            "nine_inferred_weights": [round(float(w), 10) for w in response],
            "held_out_total": round(float(matrix[holdout] @ response), 12),
            "held_out_absolute_error_budget": float(np.sum(abs(multipliers)) * cfg["per_event_assay_tolerance_design"]),
            "two_four_minimax_constant_charge_discrepancy": 1/3,
            "two_four_frequency_weighted_best_rms": rms,
            "four_photon_discrepancy_at_rms_optimum": abs(1-4*q_least_squares)}



def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
