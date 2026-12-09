"""qBounce cycle 242. Run normally to write results or with --check to verify."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def verify_source(path, data):
    import pdfplumber  # Only required for the optional native-PDF audit.

    assert hashlib.sha256(path.read_bytes()).hexdigest() == data["source"]["sha256"]
    with pdfplumber.open(path) as document:
        page = document.pages[65]
        assert not page.images
        by_colour = []
        for rgb in data["axes"]["marker_rgb"]:
            groups = defaultdict(list)
            for line in page.lines:
                if line["width"] < 0.01 and line["stroking_color"] == tuple(rgb):
                    groups[round(line["x0"], 4)].extend([line["top"], line["bottom"]])
            found = {}
            for x_pt, segments in groups.items():
                low, inner_low, inner_high, high = sorted(segments)
                assert inner_high - inner_low < 0.02
                found[x_pt] = [round((inner_low + inner_high) / 2, 4),
                               round((high - low) / 2, 4)]
            by_colour.append(found)
    blue, orange = by_colour
    assert blue.keys() == orange.keys()
    assert [[x, *blue[x], *orange[x]] for x in sorted(blue)] == data["figure_4_3"]


def local_response(frequency, contrast, sigma, target):
    mid = int(np.argmin(abs(frequency - target)))
    indices = np.arange(mid - 1, mid + 2)
    assert indices[0] >= 0 and indices[-1] < len(contrast)
    centre = frequency[mid]
    x = frequency[indices] - centre
    inv = np.linalg.inv(np.column_stack([x**2, x, np.ones(3)]))
    a, b, _ = inv @ contrast[indices]
    cov = (inv * sigma[indices]**2) @ inv.T
    vertex = -b / (2 * a)

    def derivative(t):
        coeff = np.array([2 * t, 1, 0])
        return coeff @ (inv @ contrast[indices]), np.sqrt(coeff @ cov @ coeff)

    # Fieller inversion of the slope at a proposed extreme. No division by
    # a curvature assumed known precisely, even when the quadratic is shallow.
    z = 1.959963984540054
    polynomial = [4 * (a*a - z*z*cov[0, 0]),
                  4 * (a*b - z*z*cov[0, 1]), b*b - z*z*cov[1, 1]]
    roots = np.roots(polynomial)
    if np.max(np.abs(roots.imag)) > 1e-8:
        kind, cuts = ("all" if polynomial[0] < 0 else "empty"), []
    else:
        kind = "interval" if polynomial[0] > 0 else "two_rays"
        cuts = sorted((roots.real + centre).tolist())
    slope_at_target, slope_error = derivative(target - centre)
    return {"bins_Hz": frequency[indices].tolist(), "target_Hz": target,
            "vertex_Hz": centre + vertex, "local_sigma_Hz": derivative(vertex)[1] / abs(2*a),
            "curvature_coeff_per_Hz2": a, "curvature_standard_units": a / np.sqrt(cov[0, 0]),
            "slope_at_target": slope_at_target, "slope_sigma_fixed_target": slope_error,
            "normal_95_slope_zero_set": {"type": kind, "endpoints_Hz": cuts}}


def calculate(data):
    ax = data["axes"]
    points = np.asarray(data["figure_4_3"])
    assert points.shape == (14, 5) and np.all(np.diff(points[:, 0]) > 0)
    hz_per_pt, x_zero = np.polyfit(ax["x_major_pt"], ax["x_major_Hz"], 1)
    rate_per_pt, y_zero = np.polyfit(ax["y_pdf_top_pt"], ax["y_major_mcount_per_s"], 1)
    frequency = hz_per_pt*points[:, 0] + x_zero
    contrast = rate_per_pt*(points[:, 3] - points[:, 1])  # orange minus blue
    errors = abs(rate_per_pt)*points[:, [2, 4]]
    sigma = np.linalg.norm(errors, axis=1)
    donor = local_response(frequency, contrast, sigma, data["nominal_lower_Hz"])
    z = data["airy_abs_zeros"]
    ratio = (z["9"] - z["2"]) / (z["7"] - z["1"])
    predicted = ratio * donor["vertex_Hz"]
    propagated = ratio * donor["local_sigma_Hz"]
    receiver = local_response(frequency, contrast, sigma, predicted)
    i = int(np.argmin(abs(frequency - predicted)))
    def number(x):
        return float(x)
    rows = []
    for j, row in enumerate(points):
        rows.append({"frequency_Hz": number(frequency[j]),
                     "blue_mcount_per_s": number(rate_per_pt*row[1] + y_zero),
                     "orange_mcount_per_s": number(rate_per_pt*row[3] + y_zero),
                     "contrast_mcount_per_s": number(contrast[j]),
                     "conditional_width_mcount_per_s": number(sigma[j])})
    spin = data["spin_control"]
    difference = spin["delta_nu_up_Hz"] - spin["delta_nu_down_Hz"]
    width = np.hypot(spin["sigma_up_Hz"], spin["sigma_down_Hz"])
    summary = {"airy_ratio_29_over_17": ratio, "calibration": donor, "predicted_Hz": predicted,
               "propagated_calibration_width_Hz": propagated, "holdout": receiver,
               "holdout_minus_prediction_Hz": receiver["vertex_Hz"] - predicted,
               "nearest_bin": {**rows[i], "signed_standard_units": number(contrast[i] / sigma[i]),
                               "minimum_signed_units_with_any_pair_correlation":
                                   number(contrast[i] / sum(errors[i]))},
               "independent_cycle_241_spin": {
                   "up_minus_down_Hz": difference, "conditional_width_Hz": width,
                   "difference_over_width": difference / width,
                   "normal_95_interval_Hz": [difference - 1.959963984540054*width,
                                             difference + 1.959963984540054*width]},
               "figure_rates": rows}
    assert donor["normal_95_slope_zero_set"]["type"] == "interval"
    assert receiver["normal_95_slope_zero_set"]["type"] == "all"
    assert abs(receiver["vertex_Hz"] - predicted) < 0.4
    assert 2.85 < contrast[i] / sigma[i] < 2.95
    return summary


def rounded(tree):
    if isinstance(tree, dict):
        return {k: rounded(v) for k, v in tree.items()}
    if isinstance(tree, list):
        return [rounded(v) for v in tree]
    return round(float(tree), 8) if isinstance(tree, (float, np.floating)) else tree


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--verify-pdf", type=Path)
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    if args.verify_pdf:
        verify_source(args.verify_pdf, data)
    results = rounded(calculate(data))
    path = HERE / "results.json"
    if args.check:
        assert results == json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf8")
    print("3880 OK", results["predicted_Hz"], results["holdout"]["vertex_Hz"])
