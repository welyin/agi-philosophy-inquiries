"""Recompute Virgo NE gain-transfer holdouts and the M4 intervention bound."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def run(data):
    december = data["december"]
    june = data["june"]
    relative_tx1 = december["tx1_new_gain"] / december["tx1_old_gain"]
    relative_tx2 = december["tx2_new_gain"] / december["tx2_old_gain"]
    forecast = december["tx2_old_gain"] * relative_tx1
    primary = december["rx_gain_via_tx2_W_per_V"]
    transfer = december["rx_gain_via_tx1_W_per_V"]
    old = december["old_rx_gain_W_per_V"]
    primary_offset = december["rx_offset_via_tx2_W"]
    transfer_offset = december["rx_offset_via_tx1_W"]
    test_power = december["laser_setpoint_W"]
    common_voltage = (test_power - primary_offset) / primary
    comparison_power = transfer * common_voltage + transfer_offset
    predicted = 1 + data["reference_discrepancy"]["June_team_prediction_fraction_Rx_increase_if_old_M4_only"]
    tolerance = june["rx_tx2_change_upper_fraction_reported"]
    low, high = 1 - tolerance, 1 + tolerance
    nuisance = [low / predicted, high / predicted]
    assert forecast < 0 and relative_tx1 < 1 < relative_tx2
    assert 0 < nuisance[0] < nuisance[1] < 1
    for endpoint, factor in zip((low, high), nuisance):
        assert math.isclose(factor * predicted, endpoint)
    gauge_example = [1.0, 1 / predicted, predicted]
    assert math.isclose(math.prod(gauge_example), 1)
    return {
        "december_common_gain_forecast": {
            "relative_change_tx1_percent": (relative_tx1 - 1) * 100,
            "relative_change_tx2_percent": (relative_tx2 - 1) * 100,
            "tx2_forecast_from_tx1": forecast,
            "tx2_observed": december["tx2_new_gain"],
            "observed_over_forecast_minus_one_percent": (relative_tx2 / relative_tx1 - 1) * 100
        },
        "december_rx_two_references": {
            "primary_vs_old_percent": (primary / old - 1) * 100,
            "holdout_vs_old_percent": (transfer / old - 1) * 100,
            "holdout_vs_primary_gain_percent": (transfer / primary - 1) * 100,
            "holdout_minus_primary_offset_microW": (transfer_offset - primary_offset) * 1e6,
            "example_voltage_V_not_observed": common_voltage,
            "primary_power_at_example_W": test_power,
            "holdout_power_at_example_W": comparison_power,
            "holdout_minus_primary_at_example_microW": (comparison_power - test_power) * 1e6
        },
        "june_if_baseline_comparable": {
            "M4_only_predicted_ratio": predicted,
            "reported_comparison_envelope": [low, high],
            "min_absolute_residual_percentage_points": (predicted - high) * 100,
            "permitted_other_multiplier_if_full_M4_hypothesis": nuisance,
            "minimum_compensating_attenuation_percent": (1 - high / predicted) * 100,
            "min_uniform_abs_log_change_among_two_independent_nuisances": math.log(predicted / high) / 2,
            "invisible_M4_recovery_example_other_multiplier": 1 / predicted,
            "residual_significance": None
        }
    }


def stable(value):
    if isinstance(value, dict):
        return {key: stable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [stable(item) for item in value]
    return round(value, 12) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = stable(run(json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))))
    target = HERE / "results.json"
    if args.check:
        assert output == json.loads(target.read_text(encoding="utf-8"))
        print("3874 Virgo NE, two power-transfer references and conditional M4 interval verified.")
    else:
        target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
