"""Annual clock response from published coefficients. No raw-series likelihood."""
import argparse
import hashlib
import json
from fractions import Fraction
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_input():
    return json.loads((HERE / "inputs.json").read_text(encoding="utf-8"),
                      parse_float=Fraction, parse_int=Fraction)


def box(center, width, multiple):
    return [center - multiple * width, center + multiple * width]


def rounded(obj):
    if isinstance(obj, Fraction):
        return float(f"{float(obj):.13g}")
    if isinstance(obj, dict):
        return {key: rounded(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [rounded(value) for value in obj]
    return obj


def solve(data):
    ka = data["alpha_sensitivity"]
    ion_difference = ka["ion_E3_minus_E2"]
    neutral_difference = ka["neutral_Yb_minus_Cs"] - ka["ion_E3_minus_Cs"]
    alpha, alpha_width = data["calibration"]["alpha_2023"]
    microwave, microwave_width = data["calibration"]["ion_E3_Cs_2021"]
    optical = ion_difference * alpha
    optical_width = abs(ion_difference) * alpha_width
    mix = neutral_difference / ion_difference
    forecast = microwave + mix * optical
    width = microwave_width + abs(mix) * optical_width
    # Coefficient of the cosine in parts per 10^18 for slope in 10^-9.
    to_amplitude = data["potential_cosine_at_perihelion"] * 10**9
    measured = data["holdout"]
    offset = data["neutral_only_offset_example"]
    boxes = {}
    for multiple in [1, 2]:
        cal_box = box(forecast, width, multiple)
        endpoints = [
            b + neutral_difference * a
            for a, b in product(box(alpha, alpha_width, multiple),
                                box(microwave, microwave_width, multiple))
        ]
        assert cal_box == [min(endpoints), max(endpoints)]
        tests = {}
        for name, (value, uncertainty) in measured.items():
            low, high = box(value, uncertainty, multiple)
            allowed = [low - cal_box[1], high - cal_box[0]]
            tests[name] = {
                "data_box": [low, high], "allowed_added_neutral_slope": allowed,
                "offset_zero_possible": allowed[0] <= 0 <= allowed[1],
                "example_offset_possible": allowed[0] <= offset <= allowed[1]
            }
        common_observed = [max(t["data_box"][0] for t in tests.values()),
                           min(t["data_box"][1] for t in tests.values())]
        assert common_observed[0] <= common_observed[1]
        boxes[str(multiple)] = {
            "forecast_box": cal_box, "separate": tests,
            "combined_offset_if_PSFS_tracks_Cs":
                [common_observed[0] - cal_box[1], common_observed[1] - cal_box[0]]
        }
    # Columns are alpha sensitivity, shared optical/Cs nuisance, common lapse.
    rows = [[ion_difference, 0, 0], [ka["ion_E3_minus_Cs"], 1, 0],
            [ka["neutral_Yb_minus_Cs"], 1, 0]]
    left = [-mix, -1, 1]
    assert all(sum(weight * row[i] for row, weight in zip(rows, left)) == 0
               for i in range(3))
    assert rows[0][0] * rows[1][1] != 0
    assert all(not t["example_offset_possible"] for t in boxes["2"]["separate"].values())
    historical_change = microwave + neutral_difference * optical / ka["historical_E3_minus_E2_check_only"]
    return rounded({
        "slope_unit": data["slope_unit"], "rank": 2,
        "rows": rows, "left_null_in_observation_order": left,
        "fixed_ratio_E3_E2_reconstructed": [optical, optical_width],
        "fixed_ratio_E3_E2_annual_amplitude_1e_minus18":
            [optical * to_amplitude, optical_width * to_amplitude],
        "neutral_minus_charged_E3_annual_amplitude_1e_minus18":
            [neutral_difference * alpha * to_amplitude,
             abs(neutral_difference) * alpha_width * to_amplitude],
        "neutral_Cs_prediction_and_max_one_width": [forecast, width],
        "residual_centers": {name: value - forecast for name, (value, _) in measured.items()},
        "all_marginal_boxes": boxes,
        "if_historical_ion_sensitivity_replaces_modern_at_fixed_observable":
            {"forecast": historical_change, "shift": historical_change - forecast},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = solve(read_input())
    serialized = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    destination = HERE / "results.json"
    if args.check:
        if json.loads(destination.read_text(encoding="utf-8")) != result:
            raise SystemExit("Results differ from the registered values.")
    else:
        destination.write_text(serialized, encoding="utf-8")
    print("1992", hashlib.sha256(serialized.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
