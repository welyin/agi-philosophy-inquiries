"""Pound-Snider Table I. Six-annulus thermal transfer and illumination sensitivity."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def extreme_weights(readings, weights, tv, sign):
    """Transfer at most tv probability from least to greatest signed reading."""
    ranked = sorted(range(len(weights)), key=lambda i: sign * readings[i])
    result = list(weights)
    low, high = 0, len(ranked) - 1
    remaining = tv
    while remaining > 1e-14 and low < high:
        left, right = ranked[low], ranked[high]
        moved = min(remaining, result[left], 1 - result[right])
        result[left] -= moved
        result[right] += moved
        remaining -= moved
        if result[left] < 1e-14:
            low += 1
        if result[right] > 1 - 1e-14:
            high -= 1
    assert math.isclose(sum(result), 1)
    assert sum(abs(x-y) for x, y in zip(result, weights)) / 2 <= tv + 1e-13
    return result


def compute(settings):
    tower = settings["tower_1965"]
    old = settings["thermal_measurement_1960"]
    up = tower["right_side_up_ohm"]
    down = tower["inverted_ohm"]
    weights = [x / sum(tower["area_weights"]) for x in tower["area_weights"]]
    pooled = [(x+y)/2 for x, y in zip(up, down)]
    tv = settings["design_common_illumination_total_variation"]
    low_w = extreme_weights(pooled, weights, tv, -1)
    high_w = extreme_weights(pooled, weights, tv, 1)
    t_factor = (tower["ambient_difference_assumption_K"]
                / tower["oven_temperature_swing_K"]
                / tower["temperature_slope_ohm_per_K_magnitude"])
    grav_factor = (t_factor * abs(tower["slope_in_units_1e-15_per_K"])
                   / tower["gravity_two_way_fractional_1e-15"])
    diff = tower["slope_in_units_1e-15_per_K"] - old["room_temperature_slope_in_units_1e-15_per_K"]
    return {
        "table_I_relative_shift_ohm": {
            "right_side_up_radial_area": dot(up, weights),
            "inverted_radial_area": dot(down, weights),
            "orientation_mean_radial_area": dot(pooled, weights),
            "orientation_mean_per_ring": pooled,
            "orientation_mean_range_common_weights_at_TV_bound":
                [dot(pooled, low_w), dot(pooled, high_w)],
            "extreme_common_ring_weights": [low_w, high_w]
        },
        "conditional_temperature_mismatch_mK": {
            "magnitude_per_orientation": [1000 * abs(dot(x, weights)) * t_factor
                                          for x in [up, down]],
            "orientation_mean_signed_equivalent_scale": 1000 * dot(pooled, weights) * t_factor,
            "range_at_TV_bound_signed_equivalent_scale":
                [1000 * dot(pooled, w) * t_factor for w in [low_w, high_w]]
        },
        "equivalent_fraction_of_two_way_tower_shift": {
            "orientation_mean_area_model": dot(pooled, weights) * grav_factor,
            "interval_common_weights_TV_bound": [dot(pooled, w) * grav_factor for w in [low_w, high_w]],
            "largest_magnitude_any_common_weight": max(abs(s) for s in pooled) * grav_factor,
            "temperature_coefficient_only_uncertainty_fraction":
                tower["full_length_net_temperature_correction_fraction"]
                * tower["slope_width"] / abs(tower["slope_in_units_1e-15_per_K"])
        },
        "two_published_slope_comparison": {
            "difference_in_units_1e-15_per_K": diff,
            "independent_quoted_error_sigma":
                abs(diff) / math.hypot(tower["slope_width"], old["slope_statistical_or_quoted_width"]),
            "caution": "Two nearby temperatures and distinct foils; calibration correlations unreported."
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf8"))
    data = compute(source)
    payload = json.dumps(data, indent=2) + "\n"
    target = HERE / "independent_results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf8")) == data
        print("3887 independent check OK")
    else:
        target.write_text(payload, encoding="utf8")
