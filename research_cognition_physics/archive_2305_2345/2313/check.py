"""Invert three same-matter randomized preparations with exact arithmetic."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read_bound(name, digest):
    data = (HERE / name).read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(name)
    return json.loads(data, parse_float=F)


def line_given_ratio(q, points):
    (y1, g1), (y2, g2) = points[:2]
    t1, t2 = y1 / (q + y1), y2 / (q + y2)
    contrast = (g2 - g1) / (t2 - t1)
    gp = g1 - contrast * t1
    return gp, gp + contrast


def predict(q, gp, gd, y):
    return (q * gp + y * gd) / (q + y)


def infer(points):
    (y1, g1), (y2, g2), (y3, g3) = points[:3]
    s12 = (g2 - g1) / (y2 - y1)
    s23 = (g3 - g2) / (y3 - y2)
    c = s12 / s23
    q = (y3 - c * y1) / (c - 1)
    return q, c, line_given_ratio(q, points)


def audit():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    geo, heat = [read_bound(name, digest) for name, digest in cfg["ancestors"].items()]
    traces = geo["real_steps"]
    success = traces["successful_inverse0_then1"]
    x0, x1 = success["start"], success["final_after_rejection_or_commit"]
    assert success["success"] and [x0, x1] == [[1, 5, 14, "B_daughter"], [-2, 0, 16, "B_daughter"]]
    assert traces["inverse1_then0"]["paid_mid"] == [*x0[:3], "A_parent"]
    assert traces["inverse0_then1"]["paid_mid"] == [*x1[:3], "A_parent"]
    row = geo["geometry"]["rows"][1]
    gp = row["success_gradiometer_normalized"]
    gd = row["one_conditional_hidden_transfer"]
    z = F(heat["receiver_pair_gibbs_factor_per_cell"])
    probe = cfg["receiver_probe"]
    lo, hi = probe["r_low"], probe["r_high"]
    assert hi - lo == 8 and (lo+probe["h"], hi+probe["h"]) == (5, 13)
    probabilities = [z**r for r in range(probe["r_top"] + 1)]
    norm = sum(probabilities)
    p_low, p_high = probabilities[lo] / norm, probabilities[hi] / norm
    q = p_high / p_low
    points, receipts, absolute = [], [], []
    old_batch = next(v["future_completion"] for v in geo.values()
                     if isinstance(v, dict) and "future_completion" in v)
    old_h3 = (old_batch["whole_root_and_arm_and_registered_history"]
              * old_batch["weights_over_actual_final_heat_levels"][0])
    for value in cfg["daughter_probabilities_in_test_model"]:
        t = F(value)
        forward = (1-t)*p_low
        reverse = t*p_high
        y = reverse/forward
        g = gp*(1-t) + gd*t
        points.append((y, g))
        absolute.append((forward, reverse))
        receipts.append({
            "daughter_fraction": str(t), "reverse_over_forward": str(y),
            "geometry_difference": float(g),
            "forward_given_ready_setting_and_endpoint": float(forward),
            "reverse_given_ready_setting_and_endpoint": float(reverse),
            "per_old_root_setting_endpoint_and_forward": float(old_h3*forward/8),
            "per_old_root_setting_endpoint_and_reverse": float(old_h3*reverse/8),
        })
    recovered, c, pair = infer(points)
    assert (recovered, *pair) == (q, gp, gd)
    assert predict(recovered, *pair, points[3][0]) == points[3][1]
    q_alt = q*F(3, 2)
    alt_pair = line_given_ratio(q_alt, points)
    assert all(predict(q_alt, *alt_pair, y) == g for y, g in points[:2])
    assert predict(q_alt, *alt_pair, points[2][0]) != points[2][1]
    (f1, r1), (f2, r2) = absolute[:2]
    determinant = f1*r2 - f2*r1
    low_estimate = determinant / (r2-r1)
    high_estimate = determinant / (f1-f2)
    assert (low_estimate, high_estimate) == (p_low, p_high)
    alt_packets = [(value-gp)/(gd-gp) for value in alt_pair]
    assert all(0 <= v <= 2 for v in alt_packets)
    assert all(predict(q, gp, gp, y) == gp for y, _ in points)
    (y1, g1), (y2, g2), (y3, g3) = points[:3]
    err = F(cfg["geometry_example_absolute_error"])
    a, b = abs((g2-g1)/(y2-y1)), abs((g3-g2)/(y3-y2))
    da, db = 2*err/(y2-y1), 2*err/(y3-y2)
    cmin, cmax = (a-da)/(b+db), (a+da)/(b-db)
    assert cmin > 1 and cmax < y3/y1
    def invert(ratio):
        return (y3-ratio*y1)/(ratio-1)
    return {
        "illustrated_source_h3_and_old_success_arm_probability": float(old_h3),
        "at_fixed_b_over_d": 1, "initial_final_real_matter_snapshots": [x0, x1],
        "registered_setting_predictions": receipts,
        "three_setting_identification": {"slope_ratio": str(c), "q": str(recovered),
                                         "g_P": float(pair[0]), "g_D": float(pair[1]),
                                         "fourth_predicted_g": float(predict(q,*pair,points[3][0]))},
        "two_setting_competitor_with_free_stable_endpoints": {
            "q": str(q_alt), "g_P": float(alt_pair[0]), "g_D": float(alt_pair[1]),
            "mean_relocated_packets_P_D": list(map(str, alt_packets)),
            "third_geometry": float(predict(q_alt, *alt_pair, y3))},
        "two_absolute_rate_settings_without_geometry": {
            "p_low": float(low_estimate), "p_high": float(high_estimate),
            "q": str(high_estimate/low_estimate)},
        "same_thermal_protocol_with_relay_blocked": {"q": str(q), "all_g": float(gp)},
        "bounded_g_error_exact_y_example": {"error": float(err),
                                            "q_interval": [float(invert(cmax)), float(invert(cmin))]},
        "measured_in_apparatus": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    dest = HERE / "results.json"
    data = (json.dumps(audit(), indent=2, allow_nan=False) + "\n").encode()
    if parser.parse_args().check:
        if dest.read_bytes() != data:
            raise SystemExit("2313 result mismatch")
    else:
        with dest.open("xb") as handle:
            handle.write(data)
    print("2313", sha256(data).hexdigest()[:12])
