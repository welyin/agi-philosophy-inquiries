"""Reproduce the direction-held-out H2-Y scan without rendering a figure."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def source_check(src, data):
    import pdfplumber

    assert hashlib.sha256(src.read_bytes()).hexdigest() == data["pdf_sha256"]
    with pdfplumber.open(src) as pdf:
        page = pdf.pages[data["page_index"]]
        markers = [item for item in page.curves if len(item["pts"]) == 5
                   and item["stroking_color"] == (1., 0., 0.) and item["top"] > 350]
        ticks = np.asarray(data["x_ticks_cm_and_pdf_pt"])
        claimed = np.asarray(data["cm_and_marker_center_top"])
        assert len(markers) == len(claimed)
        for item, (position, vertical) in zip(markers, claimed):
            x = (item["x0"] + item["x1"]) / 2
            y = (item["top"] + item["bottom"]) / 2
            assert abs(np.interp(x, ticks[:, 1], ticks[:, 0]) - position) < 0.01
            assert abs(y - vertical) < 0.0001


def compute(data):
    scan, dual = data["H2_Y"], data["dual_beam"]
    position, top = np.asarray(scan["cm_and_marker_center_top"]).T
    (top0, value0), (top1, value1) = scan["ticks_top_and_response_1e19"]
    response = value0 + (top - top0) * (value1 - value0) / (top1 - top0)
    left, right = position <= 0, position > 0
    assert (int(sum(left)), int(sum(right))) == (25, 4)
    slope, base = np.polyfit(position[left] / 100, 1 / response[left], 1)
    effective_b = (slope / base) * scan["yaw_inertia_kg_m2"] / scan["mass_kg"]
    predicted = 1 / (base + slope * position / 100)
    observations = []
    for cm in np.unique(position[right]):
        which = position == cm
        real, estimate = np.mean(response[which]), np.mean(predicted[which])
        observations.append({"cm": cm, "n": int(sum(which)), "mean": real,
                             "predicted": estimate, "fractional_bias": estimate / real - 1})
    flat_value = np.mean(response[position == 0])
    rmse = np.sqrt(np.mean((predicted[right] - response[right])**2))
    flat_rmse = np.sqrt(np.mean((flat_value - response[right])**2))
    # A power swap at fixed P tests the odd part of the calibrated mechanical response.
    edge = max(position)
    plus, minus = (np.mean(1 / response[position == cm]) for cm in [edge, -edge])
    odd_in_data = (plus - minus) / (plus + minus)
    power_ratio = dual["swap_ratio_design"]
    imbalance = (power_ratio - 1) / (power_ratio + 1)
    assert 1 - dual["largest_power_ratio_difference_from_one"] <= 1 / power_ratio
    odd_from_training = slope / base * edge / 100
    assert (odd_in_data < 0) and flat_rmse > 3 * rmse
    return {
        "fit_inputs": int(sum(left)), "held_out": int(sum(right)),
        "scale_1e_minus19_strain_per_count": 1/base,
        "slope_over_intercept_per_m": slope / base, "effective_horizontal_b_mm": 1000 * effective_b,
        "right_side": observations, "rmse_1e_minus19": rmse,
        "flat_center_rmse_1e_minus19": flat_rmse, "flat_to_rotation_rmse": flat_rmse / rmse,
        "two_beam_H2Y_proposal": {
            "radius_cm": edge, "right_vs_left_power_imbalance": imbalance,
            "odd_from_left_fit_at_edge": odd_from_training, "odd_from_observed_edge_signals": odd_in_data,
            "swap_signal_change_over_balanced_from_left": 2 * imbalance * odd_from_training,
            "swap_signal_change_over_balanced_from_both_edges": 2 * imbalance * odd_in_data},
        "H2X_existing_comparison_inferred_motion_fraction":
            1 / (1 + dual["H2_X_measured_overlap_gain_increase_approx_fraction"])
    }


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--source-pdf", type=Path)
    args = parser.parse_args()
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    if args.source_pdf:
        source_check(args.source_pdf, inputs["H2_Y"])
    calculated = compute(inputs)
    # Freeze numerical precision so LAPACK last-bit differences do not change audit results.
    rounded = json.loads(json.dumps(calculated), parse_float=lambda x: round(float(x), 10))
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(rounded, indent=2) + "\n", encoding="utf-8")
    else:
        assert rounded == json.loads(path.read_text(encoding="utf-8")), "results differ"
    print("3873 OK | 25 calibration and 4 direction-held-out markers | 2 positions")


if __name__ == "__main__":
    main()
