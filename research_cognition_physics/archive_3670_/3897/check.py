"""Replay the amplitude holdout from the registered sufficient statistics or source."""
import argparse
import hashlib
import io
import json
import math
import pickle
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE_SHA = "0d381f0520d5700ece811a53922850daccec87bf0e3aa18d56579437f9a0dd58"
KEYS = {"x": "opt_filt_amps_1D", "y": "opt_filt_amps_1D_y", "z": "opt_filt_amps_1D_z"}


def read_json(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def median_rank(n):
    # Largest lower (one-based) rank with total binomial tail <= 0.01.
    count = 0
    r = 0
    while 200 * (count + math.comb(n, r)) <= 2**n:
        count += math.comb(n, r)
        r += 1
    return r


def extract(path):
    import numpy as np
    from numpy.core.multiarray import _reconstruct

    class ArraysOnly(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("numpy.core.multiarray", "_reconstruct"):
                return _reconstruct
            if module == "numpy" and name in ("dtype", "ndarray"):
                return getattr(np, name)
            raise ValueError((module, name))

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA:
        raise ValueError("Unexpected source digest")
    data = ArraysOnly(io.BytesIO(raw)).load()
    groups = {}
    for axis, key in KEYS.items():
        groups[axis] = {}
        for amp, arr in data[key].items():
            if not isinstance(amp, (int, float)):
                continue
            values = list(map(float, arr))
            if not all(map(math.isfinite, values)):
                raise ValueError("Nonfinite reconstruction")
            order = sorted(values)
            rank = median_rank(len(values))
            blocks = np.array_split(arr, 3)
            groups[axis][str(int(amp))] = {
                "n": len(values), "nonpositive": sum(x <= 0 for x in values),
                "median": statistics.median(values), "mean": statistics.mean(values),
                "median_positive": statistics.median(x for x in order if x > 0),
                "median_interval_ranks": [rank, len(values) + 1 - rank],
                "median_interval": [order[rank - 1], order[-rank]],
                "three_ordered_block_medians": [float(np.median(b)) for b in blocks],
            }
    return groups


def reduced(g):
    return {k: [round(x, 8) for x in v] if isinstance(v, list) else round(v, 8) for k, v in g.items()}


def run(inputs):
    out = {}
    for axis in ("y", "z"):
        data = inputs["groups"][axis]
        low, high = sorted(map(int, data))
        a, b = data[str(low)], data[str(high)]
        factor = low / high
        ratio = factor * b["median"] / a["median"]
        interval = [factor*b["median_interval"][0]/a["median_interval"][1],
                    factor*b["median_interval"][1]/a["median_interval"][0]]
        blocks = [factor*y/x for x in a["three_ordered_block_medians"]
                  for y in b["three_ordered_block_medians"]]

        def input_offset(r):
            return low * high * (1-r) / (high*r-low)

        assert interval[0] > factor
        out[axis] = reduced({
            "low_label": low, "high_label": high,
            "unscaled_holdout_prediction": a["median"] / factor,
            "unscaled_holdout_observed": b["median"],
            "nominal_holdout_in_low_scale": ratio*high,
            "paper_factor_times_low_scale_holdout_MeV_c": ratio*high*inputs["figure_factors"][axis],
            "ratio": ratio, "ratio_from_means": factor*b["mean"]/a["mean"],
            "positive_only_ratio": factor*b["median_positive"]/a["median_positive"],
            "conditional_ratio_interval": interval,
            "all_third_pair_min_max": [min(blocks), max(blocks)],
            "equivalent_input_offset_tag_units": input_offset(ratio),
            "conditional_input_offset_interval": [input_offset(interval[1]), input_offset(interval[0])],
        })
    results = {"axes": out}
    y, z = out["y"], out["z"]
    results["common_high_over_low_gain"] = reduced({
        "minimax_fractional_point_discrepancy": abs(y["ratio"]-z["ratio"])/2,
        "minimax_center": (y["ratio"]+z["ratio"])/2,
        "conditional_joint_intersection": [max(y["conditional_ratio_interval"][0],z["conditional_ratio_interval"][0]),
                                           min(y["conditional_ratio_interval"][1],z["conditional_ratio_interval"][1])],
        "conditional_common_input_offset_intersection_tag_units":
            [max(y["conditional_input_offset_interval"][0],z["conditional_input_offset_interval"][0]),
             min(y["conditional_input_offset_interval"][1],z["conditional_input_offset_interval"][1])],
    })
    assert results["common_high_over_low_gain"]["conditional_joint_intersection"][0] <= results["common_high_over_low_gain"]["conditional_joint_intersection"][1]
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = read_json("inputs.json")
    if args.extract and extract(args.extract) != inputs["groups"]:
        raise ValueError("Source extraction differs")
    out = run(inputs)
    if args.check:
        if out != read_json("results.json"):
            raise ValueError("Results differ")
        print("3897 OK")
    else:
        print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
