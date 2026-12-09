"""Cross-material signed optical splittings and a force-matrix trace check."""

import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def minimax_radius(xs, ys):
    """Smallest additive error making the slope intervals intersect."""
    radii = [abs(ys[i] * xs[j] - ys[j] * xs[i]) / (abs(xs[i]) + abs(xs[j]))
             for i, j in itertools.combinations(range(len(xs)), 2)]
    radius = max(radii)
    axes = [sorted(((y - radius) / x, (y + radius) / x)) for x, y in zip(xs, ys)]
    low = max(pair[0] for pair in axes)
    high = min(pair[1] for pair in axes)
    assert abs(high - low) < 1e-10
    return {"minimum_max_error_cm": radius, "slope_cm_per_meV": (low + high) / 2}


def evaluate(inp):
    samples = inp["spinel"]
    zinc = samples[inp["calibrator"]]
    scale = zinc["split_cm"] / zinc["Jeff_meV"]
    scale_nn = zinc["split_cm"] / zinc["Jnn_meV"]
    factor = inp["inverse_cm_per_meV"] * inp["spin"] ** 2
    predictions = {}
    for sample, row in samples.items():
        pred = scale * row["Jeff_meV"]
        predictions[sample] = {
            "predicted_cm": pred, "observed_cm": row["split_cm"],
            "observed_minus_predicted_cm": row["split_cm"] - pred,
            "common_nn_only_cm": scale_nn * row["Jnn_meV"],
            "monoxide_slope_cm": inp["monoxide_slope"] * factor * row["Jeff_meV"]
        }
    trace_i = trace_ii = lower = upper = 0
    half = inp["table_rounding_halfstep_cm"]
    for ixy, iz, iixy, iiz in inp["Cd_fitted_model_four_optical_modes_cm"]:
        trace_i += iz**2 - ixy**2
        trace_ii += iiz**2 - iixy**2
        for coeff, val in [(1, iz), (-1, ixy), (2, iiz), (-2, iixy)]:
            ends = sorted([coeff * (val - half)**2, coeff * (val + half)**2])
            lower += ends[0]
            upper += ends[1]
    assert lower < 0 < upper
    assert predictions["Cd"]["common_nn_only_cm"] > 0 > predictions["Cd"]["predicted_cm"]
    ys = [row["split_cm"] for row in samples.values()]
    return {
        "Zn_slope_cm_per_meV": scale,
        "Zn_dimensionless_slope": scale / factor,
        "signed_split_cm_singlet_minus_doublet": predictions,
        "Cd_separate_observed_minus_predicted_cm":
            inp["Cd_separate_optical_report_cm"] - predictions["Cd"]["predicted_cm"],
        "central_values_all_three_minimax": {
            key: minimax_radius([row[key] for row in samples.values()], ys)
            for key in ("Jeff_meV", "Jnn_meV")},
        "Cd_model_trace_in_inverse_cm_squared": {
            "I": trace_i, "II": trace_ii, "I_plus_2II": trace_i + 2 * trace_ii,
            "rounding_enclosure": [lower, upper]}
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = evaluate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    result = HERE / "results.json"
    if args.check:
        expected = json.loads(result.read_text(encoding="utf-8"))
        def compare(a, b):
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
            if isinstance(a, list):
                return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
            return math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11)
        if not compare(data, expected):
            raise SystemExit("3542 results differ")
        print("3542 OK")
    else:
        result.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
