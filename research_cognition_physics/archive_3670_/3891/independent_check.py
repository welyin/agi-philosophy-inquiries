"""Cross-check published stretched-mode frequencies across synthetic scaffold families."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def gain_interval(co, cn, tolerance):
    lower = max((y-tolerance)/(x+tolerance) for x, y in zip(co, cn))
    upper = min((y+tolerance)/(x-tolerance) for x, y in zip(co, cn))
    return lower, upper


def compute(inputs):
    co = inputs["co_peak_cm_inverse"]
    cn = inputs["cn_peak_cm_inverse"]
    start_gain = cn[0] / co[0]
    prediction = [start_gain*x for x in co]
    # The highest and lowest ratios form the active pair at the minimax solution.
    best_gain = (cn[0]+cn[-1]) / (co[0]+co[-1])
    t_star = (cn[0]-best_gain*co[0]) / (1+best_gain)
    lo, hi = gain_interval(co, cn, t_star)
    assert math.isclose(lo, hi) and math.isclose(hi, best_gain)
    assert gain_interval(co, cn, t_star-1e-6)[0] > gain_interval(co, cn, t_star-1e-6)[1]

    witness = []
    for x, y in zip(co, cn):
        # Split the residual, with opposite signs, between the two true frequencies.
        dx = (y-best_gain*x)/(1+best_gain)
        x_new = x + dx
        y_new = y - dx
        assert abs(dx) <= t_star+1e-12 and math.isclose(y_new, best_gain*x_new)
        witness.append([x_new, y_new])

    slope = (cn[-1]**2-cn[0]**2) / (co[-1]**2-co[0]**2)
    predictions = [math.sqrt(cn[0]**2+slope*(x**2-co[0]**2)) for x in co]
    residuals = [cn[i]-predictions[i] for i in [1, 2]]
    tol_checks = {}
    for tol in inputs["test_tolerances_cm_inverse"]:
        low, high = gain_interval(co, cn, tol)
        tol_checks[str(tol)] = {"ratio_bounds": [low, high], "compatible": low <= high}
    return {
        "baseline_scale":start_gain, "predicted_cn_from_single_scale":prediction,
        "cn_observed_minus_prediction":[a-b for a, b in zip(cn, prediction)],
        "end_to_start_frequency_squared_ratio":[(co[-1]/co[0])**2, (cn[-1]/cn[0])**2],
        "shared_scale_minimax":{"scale":best_gain, "abs_tolerance_cm_inverse":t_star,
                                "adjusted_feasible_co_cn":witness, "checks":tol_checks},
        "signed_response":{"slope_in_squared_frequency":slope, "holdout_indices":[1, 2],
                           "cn_predictions":[predictions[1], predictions[2]],
                           "cn_observed_minus_prediction":residuals,
                           "holdout_rms_cm_inverse":math.sqrt(sum(r*r for r in residuals)/2)}
    }


def matches(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    option = parser.add_mutually_exclusive_group(required=True)
    option.add_argument("--check", action="store_true")
    option.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    actual = compute(data)
    out = HERE/"independent_results.json"
    if args.write:
        out.write_text(json.dumps(actual, indent=2)+"\n", encoding="utf-8")
    else:
        assert matches(actual, json.loads(out.read_text(encoding="utf-8")))
        print("3891 independent OK")
