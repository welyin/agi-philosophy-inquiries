"""Check Kamsma's published CD4 time constants against independently defined force-work tests."""
import argparse
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = json.loads((HERE / "inputs.json").read_bytes())


def bounds(values):
    return [min(values), max(values)]


def rounded(value):
    if isinstance(value, float):
        return round(value, 10)
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    return value


def fold_odds(row):
    _, native, en, unfolded, eu = row
    return unfolded / native, [(unfolded - eu) / (native + en), (unfolded + eu) / (native - en)]


def make_results():
    instrument = SOURCE["apparatus"]
    thermal = instrument["boltzmann_pN_nm_per_K"] * (273.15 + instrument["temperature_c"])
    pos_n, err_n = instrument["native_peak_nm"]
    pos_u, err_u = instrument["unfolded_peak_nm"]
    distance = pos_u - pos_n
    distance_box = [distance - err_n - err_u, distance + err_n + err_u]
    rows = SOURCE["dwells"]["rows"]
    forces = [row[0] for row in rows]
    odds = [fold_odds(row)[0] for row in rows]
    odds_box = [fold_odds(row)[1] for row in rows]
    radius = SOURCE["protocol"]["force_rounding_scenario_each_pN"]
    force_boxes = [[f - radius, f + radius] for f in forces]
    split = SOURCE["protocol"]
    anchor = split["primary_anchor_row_zero_based"]

    windows = []
    for left, right in [(0, 1), (1, 2), (0, 2)]:
        step = forces[right] - forces[left]
        required_log_gain = math.log(odds[right] / odds[left])
        log_box = [math.log(odds_box[right][0] / odds_box[left][1]),
                   math.log(odds_box[right][1] / odds_box[left][0])]
        required_dx = thermal * required_log_gain / step
        dx_box = [thermal * log_box[0] / (step + 2 * radius),
                  thermal * log_box[1] / (step - 2 * radius)]
        assert 0 < dx_box[0] <= required_dx <= dx_box[1] < distance_box[0]
        windows.append({
            "from_to_pN": [forces[left], forces[right]],
            "required_force_averaged_extension_nm": required_dx,
            "required_extension_box_nm_fit_and_force_rounding": dx_box,
            "minimum_difference_from_pooled_nm_in_box": distance_box[0] - dx_box[1],
            "required_true_force_step_pN_if_pooled_extension": thermal * required_log_gain / distance,
            "required_force_gain_true_over_display_if_pooled": required_dx / distance,
            "force_gain_box_with_fit_and_rounding": [dx_box[0] / distance_box[1], dx_box[1] / distance_box[0]]
        })

    held = []
    for target in split["primary_held_out_rows_zero_based"]:
        step = forces[target] - forces[anchor]
        prediction = odds[anchor] * math.exp(step * distance / thermal)
        forecast_box = [odds_box[anchor][0] * math.exp((step - 2 * radius) * distance_box[0] / thermal),
                        odds_box[anchor][1] * math.exp((step + 2 * radius) * distance_box[1] / thermal)]
        assert forecast_box[0] > odds_box[target][1]
        held.append({
            "target_force_pN": forces[target], "forecast_odds": prediction,
            "published_dwell_odds": odds[target], "forecast_over_observed": prediction / odds[target],
            "forecast_box_fit_and_force_rounding": forecast_box,
            "observed_box_fit": odds_box[target],
            "minimum_ratio_in_boxes": forecast_box[0] / odds_box[target][1]
        })

    def weight(values):
        low, middle, high = values
        return (middle - low) / (high - low)

    def interpolate(left, right, fraction):
        return math.exp((1 - fraction) * math.log(left) + fraction * math.log(right))

    w_display = weight(forces)
    w_required = weight([math.log(value) for value in odds])
    w_allowed = bounds([weight(values) for values in product(*force_boxes)])
    exact_fit_box = [interpolate(odds_box[0][i], odds_box[2][i], w_display) for i in (0, 1)]
    wider_fit_box = [interpolate(odds_box[0][i], odds_box[2][i], w_allowed[i]) for i in (0, 1)]
    halfwidth_needed = abs((forces[1] - forces[0]) - (forces[2] - forces[0]) * w_required) / 2
    assert exact_fit_box[0] > odds_box[1][1]
    assert w_allowed[0] < w_required < w_allowed[1]
    assert 0 < halfwidth_needed < radius
    new_forces = [forces[0] + halfwidth_needed, forces[1] - halfwidth_needed, forces[2] + halfwidth_needed]
    assert abs(weight(new_forces) - w_required) < 1e-12
    return rounded({
        "thermal_pN_nm": thermal, "pooled_peak_gap_nm": distance,
        "rates_per_s_N_to_U_U_to_N": [[1 / row[1], 1 / row[3]] for row in rows],
        "odds_U_over_N": odds, "odds_from_reported_fit_boxes": odds_box,
        "force_integral_holdouts": held, "force_intervals": windows,
        "endpoint_only_middle_holdout": {
            "predicted_at_printed_forces": interpolate(odds[0], odds[2], w_display),
            "observed": odds[1], "predicted_box_fit_at_printed": exact_fit_box,
            "predicted_box_fit_and_rounding": wider_fit_box,
            "required_force_fraction_at_observed_central_odds": w_required,
            "allowed_fraction_from_rounding": w_allowed,
            "minimum_per_reading_force_perturbation_for_affine_log_odds_pN": halfwidth_needed,
            "example_forces_pN_that_interpolate": new_forces
        }
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    flags = parser.parse_args()
    result = (json.dumps(make_results(), indent=2, allow_nan=False) + "\n").encode()
    target = HERE / "results.json"
    if flags.check:
        if target.read_bytes() != result:
            raise SystemExit("2268 result mismatch")
    else:
        target.write_bytes(result)
    print("2268", sha256(result).hexdigest()[:12])
