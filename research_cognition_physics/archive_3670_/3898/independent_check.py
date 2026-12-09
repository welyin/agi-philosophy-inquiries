"""Independent same-sphere test of a common transfer of the charge-monitor impulse."""

import argparse
import hashlib
import itertools
import json
import math
import pickle
from pathlib import Path


HERE = Path(__file__).resolve().parent
EVENT_HASH = "7fd0b4c7ca92af06b8702d73d7550e03075e0fe9107f08ba475f8fcbbde3a9b4"
FITS_HASH = "96e9c877ad2155574ad5008ffe55361f44bd72bc855da125647b02db36e00a6f"


class ArrayReader(pickle.Unpickler):
    def find_class(self, module, name):
        names = {"numpy": {"ndarray", "dtype"}, "numpy.core.multiarray": {"_reconstruct", "scalar"},
                 "numpy._core.multiarray": {"_reconstruct", "scalar"}}
        if name not in names.get(module, ()):
            raise ValueError(f"Unsupported object in the frozen public file: {module}.{name}")
        return super().find_class(module, name)


def worst_matched_count(first, second, limit):
    """Maximum number of pair sums <= limit over permutations of equal marginals."""
    low = sorted(second)
    used = 0
    for high in sorted(first, reverse=True):
        if high + low[used] <= limit:
            used += 1
    return used


def solve(rows):
    diff = [v[2] - v[3] for v in rows]
    signal = [v[4] for v in rows]
    pairs = [(abs(diff[j] * signal[i] - diff[i] * signal[j]) /
              (abs(diff[i]) + abs(diff[j])), i, j)
             for i, j in itertools.combinations(range(len(rows)), 2)
             if abs(diff[i]) + abs(diff[j]) > 0]
    radius, i, j = max(pairs)
    assert diff[i] > 0 > diff[j] and signal[i] < 0 and signal[j] < 0
    weight = -diff[j] / (diff[i] - diff[j])
    common_k = (signal[i] - signal[j]) / (diff[i] - diff[j])
    assert abs(weight * diff[i] + (1 - weight) * diff[j]) < 1e-12
    assert abs(radius - max(abs(y - common_k * d) for y, d in zip(signal, diff))) < 1e-9
    return radius, i, j, weight, common_k


def extract(raw):
    import numpy as np

    path = raw / "20231030_2.pkl"
    if not path.exists():
        path = raw / "pulse_recon_no_sub_refined_20231030_2.pkl"
    fit_path = raw / "xtalk_fits_20231030_2.npy"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EVENT_HASH
    assert hashlib.sha256(fit_path.read_bytes()).hexdigest() == FITS_HASH
    with path.open("rb") as handle:
        events = list(ArrayReader(handle).load().values())
    rows, noise = [], []
    for idx, event in enumerate(events, 1):
        x_raw, y_raw, _ = event["refined_OF_amps"]
        rows.append([idx, round(event["charge_after"] - event["charge_before"]),
                     float(0.708 * x_raw), float(0.708 * event["refined_x_amp_sub"]),
                     float(0.763 * y_raw)])
        noise.append(0.763 * np.asarray(event["random_recon"]["y"]))
    radius, i, j, w, _ = solve(rows)
    first, second = w * noise[i], (1 - w) * noise[j]
    assert len(first) == len(second) == 1000
    # Keep sufficient counts; a fresh source extraction reproduces means and all counts.
    audit = []
    for s in [1.0, .85]:
        threshold = -radius + 270 / s
        second_sorted = np.sort(second)
        cross = int(np.searchsorted(second_sorted, threshold - first, side="right").sum())
        audit.append({"scale": s, "cartesian_product_hits": cross,
                      "maximum_hits_one_to_one": worst_matched_count(first, second, threshold)})
    return {
        "data_url": "https://github.com/Moore-Lab/decay_analysis/tree/33d31f2f294605db90b155298c84909195d47fb7/data/20231030_2",
        "event_sha256": EVENT_HASH, "xtalk_sha256": FITS_HASH,
        "event_columns": ["1-based row", "charge e", "x before (MeV/c)", "x after (MeV/c)",
                          "contemporaneous y (MeV/c)"],
        "events": rows, "projection_budget_MeV_c": 270.0,
        "electrical_fit_columns": ["input amplitude", "mean", "SE of mean", "width",
                                   "SE of width", "drive index", "response index", "algorithm 0=1D 1=3D"],
        "electrical_fit_rows": np.load(fit_path, allow_pickle=False).tolist(),
        "background_rows_each": len(first), "background_audit": audit,
    }


def calculate(info):
    rows = info["events"]
    radius, i, j, w, k = solve(rows)
    P = info["projection_budget_MeV_c"]
    example = []
    for pos in [i, j]:
        idx, charge, before, after, y = rows[pos]
        d = before - after
        bounds = sorted([(y-P)/d, (y+P)/d])
        example.append({"row": idx, "charge_e": charge, "uncorrected_x": before,
                        "corrected_x": after, "modeled_subtraction_x": d,
                        "observed_y": y, "admissible_k_if_no_other_noise": bounds})
    fits = {(int(r[5]), int(r[6]), int(r[7])): r for r in info["electrical_fit_rows"]}
    ratios = {name: {"x_drive_y_over_x": fits[0, 1, a][1] / fits[0, 0, a][1],
                     "x_drive_z_over_x": fits[0, 2, a][1] / fits[0, 0, a][1]}
              for a, name in enumerate(("one_direction_filter", "three_direction_filter"))}
    N = info["background_rows_each"]
    return {"same_sphere_events": len(rows), "single_particle_budget_MeV_c": P,
            "electrical_ratios_in_their_own_templates": ratios,
            "maximizing_pair": example, "weight_on_first": w,
            "minimax_common_k": k, "minimax_abs_residual_MeV_c": radius,
            "minimum_extra_y_after_allowing_physical_source_MeV_c": radius-P,
            "minimum_extra_at_scale_0_85_MeV_c": .85*radius-P,
            "ordinary_y_background_comparison": [
                {**r, "signed_threshold_nominal_units": -radius+P/r["scale"],
                 "product_denominator": N*N, "arbitrary_matching_denominator": N}
                for r in info["background_audit"]]}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    a, b = [-3, 1, 2, 5], [-8, -2, 0, 4]
    for t in (-10, -2, 0, 4, 15):
        answer = max(sum(x+y <= t for x,y in zip(a, perm)) for perm in itertools.permutations(b))
        assert answer == worst_matched_count(a, b, t)
    ip, op = HERE / "independent_inputs.json", HERE / "independent_results.json"
    if args.extract:
        info = extract(args.extract)
        if args.check:
            assert info == json.loads(ip.read_text(encoding="utf-8"))
        else:
            dump(ip, info)
    result = calculate(json.loads(ip.read_text(encoding="utf-8")))
    if args.check:
        assert result == json.loads(op.read_text(encoding="utf-8"))
    else:
        dump(op, result)
    print("3898 independent: %.4f MeV/c" % result["minimax_abs_residual_MeV_c"])


if __name__ == "__main__":
    main()
