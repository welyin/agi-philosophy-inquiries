"""Force clamp, position and dwell-time cross-checks for four printed rows."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def box(v):
    return (v[0]-v[1], v[0]+v[1])


def intersects(a, b):
    return max(a[0], b[0]) <= min(a[1], b[1])


def ratio(a, b):
    assert a[0] > 0 and b[0] > 0
    return a[0]/b[1], a[1]/b[0]


def tidy(tree):
    if isinstance(tree, dict):
        return {k: tidy(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return [tidy(v) for v in tree]
    return round(tree, 8) if isinstance(tree, float) else tree


def check_secant_identity():
    # Weighted least squares with intercept for a visibly non-linear response.
    f = [0., .12, .27, .5]
    y = [x + 2*x*x for x in f]
    w = [1., 3., 2., 4.]
    fbar = sum(j*x for j,x in zip(w,f))/sum(w)
    ybar = sum(j*x for j,x in zip(w,y))/sum(w)
    slope = sum(k*(a-fbar)*(b-ybar) for k,a,b in zip(w,f,y))/sum(k*(a-fbar)**2 for k,a in zip(w,f))
    pairs = [(w[i]*w[j]*(f[j]-f[i])**2, (y[j]-y[i])/(f[j]-f[i]))
             for i,j in itertools.combinations(range(len(f)), 2)]
    reconstructed = sum(q*s for q,s in pairs)/sum(q for q,_ in pairs)
    assert abs(slope-reconstructed)<1e-12 and 1<slope<3


def calculate(d):
    kbt = d["T_K"]*d["boltzmann_J_per_K"]*1e21
    baseline = d["rows"][d["baseline"]]
    tr = ratio(box(baseline["plateau_length_nm"]), box(baseline["slope_per_pN"]))
    tr0 = baseline["plateau_length_nm"][0]/baseline["slope_per_pN"][0]
    results, scale_boxes, required = {}, [], []
    for name, row in d["rows"].items():
        x, s = row["plateau_length_nm"], row["slope_per_pN"]
        c = row["minus_intercept"]
        observed = box(s)
        sf = ratio(box(x), tr)
        midpoint = ratio(box(c), observed)
        scale_boxes.append(ratio(box(x), observed))
        needed = abs(kbt*s[0]-x[0])/(x[1]+kbt*s[1])
        required.append(needed)
        results[name] = {
            "measured_clamp_slope_per_pN": s,
            "reported_plateau_length_nm": x,
            "kBT_times_slope_nm": kbt*s[0],
            "raw_effective_scale_pN_nm": x[0]/s[0],
            "effective_scale_box": scale_boxes[-1],
            "absolute_common_width_multiplier_required": needed,
            "clamp_midpoint_pN": c[0]/s[0],
            "clamp_midpoint_outer_box_pN": midpoint,
            "pull_midpoint_pN": row["pull_midpoint_pN"],
            "midpoint_outer_boxes_overlap": intersects(midpoint,box(row["pull_midpoint_pN"]))
        }
        if name != d["baseline"]:
            assert intersects(sf, observed)
            pred_s = x[0]/tr0
            results[name].update({
                "withheld_slope_prediction_and_box": [pred_s, sf],
                "odds_factor_predicted_for_step": math.exp(pred_s*d["odds_force_step_pN"]),
                "odds_factor_from_experimental_fitted_slope": math.exp(s[0]*d["odds_force_step_pN"])
            })
    common = [max(b[0] for b in scale_boxes), min(b[1] for b in scale_boxes)]
    assert common[0] <= tr0 <= common[1] < kbt
    assert all(r["midpoint_outer_boxes_overlap"] for r in results.values())
    assert intersects(box(d["paper_text_P5ab_Mg_effective_length_nm"]),box(baseline["plateau_length_nm"]))
    assert kbt*box(baseline["slope_per_pN"])[0] > box(baseline["plateau_length_nm"])[1]
    check_secant_identity()
    return tidy({
        "round": 2047, "kBT_pN_nm": kbt,
        "baseline_scale_pN_nm": tr0, "baseline_scale_box": tr,
        "intersection_all_scale_boxes_pN_nm": common,
        "all_joint_scales_over_kBT": [v/kbt for v in common],
        "absolute_minimum_width_multiplier_all": max(required),
        "P5ab_Mg_absolute_box_separation_nm":
            kbt*box(baseline["slope_per_pN"])[0]-box(baseline["plateau_length_nm"])[1],
        "rows": results,
        "counterexample_probability_unfolded_after_folded_start": [
            (1-math.exp(-2*r*d["counterexample_duration_s"]))/2
            for r in d["counterexample_rates_per_s_at_coexistence"]]
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inp = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    payload = (json.dumps(calculate(inp), indent=2)+"\n").encode()
    path = HERE / "results.json"
    if args.check:
        if path.read_bytes().replace(b"\r\n", b"\n") != payload:
            raise SystemExit("Stored results differ")
    else:
        path.write_bytes(payload)
    print("2047 verified", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
