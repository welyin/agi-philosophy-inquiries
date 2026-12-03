"""Test simultaneous optical/electrical nulls in the actual NIST ACR IIb tables."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def matched_powers(r):
    # Each column is the normalized two-thermometer response per electrical unit.
    inv = 1 / r
    diff = inv[1] - inv[0]
    weight1 = diff[1] / (diff[1] - diff[0])
    fractions = np.array([weight1, 1 - weight1])
    net = 1 / (inv[0] @ fractions)
    powers = net * fractions
    assert np.allclose(inv @ powers, 1, rtol=0, atol=2e-13)
    return weight1, net, powers


def calculate(inp):
    r = np.array(inp["R0_rows_GRT_columns_heater"])
    err = np.array(inp["table4_fractional_repeatability_percent"]) / 100
    tr = inp["table1_IIb_effective_window_transmission"]
    held_out = r[0, 0] * r[1, 1] / r[1, 0]
    f, net, powers = matched_powers(r)
    ratio = r[0] / r[1]
    # For positive source mixes, ratio must lie between these two column ratios.
    for x in [0, 0.08, 0.3, 0.75, 1]:
        y = (1 / r) @ [x, 1 - x]
        assert ratio.min() - 1e-14 <= y[1] / y[0] <= ratio.max() + 1e-14
    boxes = []
    for repeat in [1, 2, 5]:
        lo, hi = r * (1 - repeat * err), r * (1 + repeat * err)
        # Reciprocal input entries are independent coordinates for the rectangle.
        # The solver's rational functions are fractional-linear in each coordinate.
        # Check the sign of the denominators throughout via monotone reciprocal bounds.
        dmin = 1/hi[1] - 1/lo[0]
        dmax = 1/lo[1] - 1/hi[0]
        assert dmin[0] > 0 and dmin[1] > dmax[0]
        determinant_gap = (1/hi[0, 0]) / (1/lo[1, 0]) - (1/lo[0, 1]) / (1/hi[1, 1])
        assert determinant_gap > 0
        samples = []
        for signs in itertools.product([-1, 1], repeat=4):
            fc, nc, _ = matched_powers(r * (1 + repeat * err * np.reshape(signs, (2, 2))))
            samples.append([fc, nc])
        extrema = np.array(samples)
        boxes.append({"repeatability_multipliers": repeat,
            "relative_signed_first_heater_weight_range": [extrema[:, 0].min(), extrema[:, 0].max()],
            "net_reported_power_per_external_trap_range": [extrema[:, 1].min(), extrema[:, 1].max()],
            "positive_mix_minimum_common_multiplicative_slack": math.sqrt(min(lo[0]/hi[1])) - 1})
    def clean(o):
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, float):
            return float(format(o, ".12g"))
        return o
    return clean({"round": inp["round"],
        "heldout_GRT1_heater2_rank_one_prediction": held_out,
        "measured_GRT1_heater2": r[0, 1],
        "measured_over_rank_one_prediction": r[0, 1]/held_out,
        "per_cell_min_multiplicative_factor_for_rank_one": (r[0, 1]/held_out)**0.25,
        "positive_mixture_response_ratio_extremes": [ratio.min(), ratio.max()],
        "best_common_multiplicative_slack_for_both_thermometers": math.sqrt(min(ratio)) - 1,
        "first_column_overlap_threshold_in_table4_repeatability_units":
                  min((r[0]-r[1])/(r[0]*err[0]+r[1]*err[1])),
        "signed_first_heater_share_of_net_input": f,
        "signed_reported_equivalent_powers_per_external_trap_W": powers,
        "net_equivalent_power_per_external_trap_W": net,
        "example_reported_equivalent_increments_uW": powers * inp["scale_example_upstream_uW"],
        "standard_GRT1_heater1_window_adjusted_trap_over_ACR": tr/r[0, 0],
        "signed_net_over_independent_window_transmission": net/tr,
        "conditional_rectangles": boxes})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    data = (json.dumps(calculate(inputs), indent=2, allow_nan=False) + "\n").encode("utf8")
    dest = HERE / "results.json"
    if args.check:
        if dest.read_bytes() != data:
            raise SystemExit("2367 result mismatch")
    else:
        with dest.open("xb") as out:
            out.write(data)
    print("2367", hashlib.sha256(data).hexdigest()[:12])
