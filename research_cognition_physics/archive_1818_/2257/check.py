"""Reproduce the retrospective direction-by-station test from printed tables."""

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(x) for key, x in value.items()}
    if isinstance(value, list):
        return [rounded(x) for x in value]
    if isinstance(value, float):
        return round(value, 11) + 0.0
    return value


def run(data):
    table = data["table4_origin_fixed"]
    unit = data["slope_increment_unit"]
    def cell(name):
        _, inc, error = table[name]
        return 1 + inc*unit, error*unit
    uf, suf = cell("upper_fill")
    ue, sue = cell("upper_empty")
    le, sle = cell("lower_empty")
    # Only these three are available when predicting the fourth.
    heldout_prediction = le*uf/ue
    lf, slf = cell("lower_fill")
    def interval(k):
        lo = (lf-k*slf)*(ue-k*sue)/((le+k*sle)*(uf+k*suf))
        hi = (lf+k*slf)*(ue+k*sue)/((le-k*sle)*(uf-k*suf))
        return [lo, hi]
    thresholds = [0., 2.]
    for _ in range(60):
        mid = sum(thresholds)/2
        if interval(mid)[0] > 1:
            thresholds[0] = mid
        else:
            thresholds[1] = mid
    crit = sum(thresholds)/2
    assert abs(interval(crit)[0] - 1) < 1e-13
    assert interval(1)[0] > 1 and interval(2)[0] < 1
    ref = data["table5"]["typical_signed_signal_microgal"]
    assert ref[2] == ref[0]-ref[1] and ref[0] > 0 > ref[1]
    # On repeated equal-magnitude jumps use a fixed, common additive offset in fills,
    # permitting a common change of gain in fills and fixed station gains.
    k_upper, k_lower = uf-ue, lf-le
    offset = (k_lower-k_upper)/(1/ref[1] - 1/ref[0])
    common_gain = k_upper-offset/ref[0]
    base_upper, base_lower = ue*ref[0], le*ref[1]
    model_fill = [base_upper+common_gain*ref[0]+offset,
                  base_lower+common_gain*ref[1]+offset]
    assert math.isclose(model_fill[0]/ref[0],uf)
    assert math.isclose(model_fill[1]/ref[1],lf)
    # Common microgal term cancels in an actual same-event two-instrument difference.
    assert math.isclose((model_fill[0]-model_fill[1] -
                         (base_upper-base_lower))/ref[2],common_gain)
    dfill, dsf = cell("difference_fill")
    dempty, dse = cell("difference_empty")
    freed = data["table3_free_intercept_upper_fill"]
    assert table["difference_fill"][0] < min(table[name][0] for name in ("upper_fill", "lower_fill"))
    assert table["difference_empty"][0] < min(table[name][0] for name in ("upper_empty", "lower_empty"))
    return rounded({
        "three_calibration_slopes_upper_fill_upper_empty_lower_empty": [uf,ue,le],
        "held_out_lower_fill_prediction_under_separability": heldout_prediction,
        "held_out_published_lower_fill_slope_and_formal_error": [lf,slf],
        "observed_minus_predicted_slope": lf-heldout_prediction,
        "slope_ratio_observed_over_predicted": lf/heldout_prediction,
        "ratio_range_one_printed_formal_width_each": interval(1),
        "ratio_range_two_printed_formal_widths_each": interval(2),
        "least_equal_width_multiplier_including_unity": crit,
        "residual_times_typical_signed_lower_signal_microgal": (lf-heldout_prediction)*ref[1],
        "typical_equal_jump_countermodel": {
            "common_fill_offset_microgal": offset,
            "common_additive_change_in_slope": common_gain,
            "resulting_individual_fill_signals_microgal": model_fill,
            "assumptions": "Representative constant water jumps with the printed typical signals, not a reconstruction of unequal historical jumps."
        },
        "same_data_differenced_station_slope_fill_minus_empty": dfill-dempty,
        "difference_formal_shape_error_sum": dsf+dse,
        "upper_fill_free_minus_fixed_intercept_slope": 1+unit*freed["slope_increment"]-uf
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    config = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    output = (json.dumps(run(config),ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    dest = HERE / "results.json"
    if args.check:
        assert dest.read_bytes() == output
    else:
        dest.write_bytes(output)
    print("2257",hashlib.sha256(output).hexdigest()[:12])
