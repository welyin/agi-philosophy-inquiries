"""Replay the two published summaries and the prospective angle-tagged contrast."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def calculate():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    al, w, design = data["munich"], data["vienna"], data["illustrative_holdout"]
    low, high = al["peak_mV_low_high"]
    low_e, high_e = al["assigned_eV_low_high"]
    gain_low, gain_high = low_e / low, high_e / high
    compromise = 2 / (1 / gain_low + 1 / gain_high)
    worst_error = max(abs(compromise / gain - 1) for gain in (gain_low, gain_high))
    ratio_counts = al["count_per_day_low_high"][0] / al["count_per_day_low_high"][1]
    box = (al["printed_rate_ratio"] - sum(al["ratio_stat_sys"])
           - al["model_ratio"] - sum(al["model_ratio_stat_sys"]))
    x, s, cosine = (design["nominal_first_photon_fraction"],
                    design["remaining_velocity_fraction"], design["calibrated_mean_abs_cosine"])
    r1, r2 = high_e * x*x, high_e * (1-x)**2
    cross = 2 * math.sqrt(r1 * r2)
    centers = [r1 + r2 + sign * s * cross * cosine for sign in (-1, 1)]
    # Stop before the second kick plus final kinetic energy equals total transferred energy.
    for c in (-1., -cosine, 0., cosine, 1.):
        for remaining in (0., s, 1.):
            paid = (1-remaining**2)*r1 + (remaining**2*r1+r2+remaining*cross*c)
            assert math.isclose(paid, r1+r2+remaining*cross*c, abs_tol=1e-10)
    assert math.isclose(compromise / gain_low - 1, 1 - compromise / gain_high)
    assert math.isclose(ratio_counts, al["printed_rate_ratio"], abs_tol=0.01)
    rounded = lambda value: round(value, 10)
    return {
        "round": data["round"],
        "vienna_common_cascade": {
            "events_per_hour": rounded(w["excess"] / w["count_hours"]),
            "measured_over_conditioned_rate_model": rounded(w["excess"] / w["corrected_model"]),
            "deviation_in_measured_count_errors_only": rounded((w["excess"]-w["corrected_model"])/w["excess_error"])
        },
        "munich_two_recoil_families": {
            "electron_linear_scale_eV": [rounded(v*al["electron_cal_eV_per_mV"]) for v in (low, high)],
            "low_held_out_using_high_eV": rounded(low*gain_high),
            "held_out_minus_assigned_eV": rounded(low*gain_high-low_e),
            "minimax_common_gain_eV_per_mV": rounded(compromise),
            "unavoidable_worst_relative_error_zero_intercept_linear_gain": rounded(worst_error),
            "count_ratio_from_rates": rounded(ratio_counts),
            "difference_of_printed_data_and_model_ratios": rounded(al["printed_rate_ratio"]-al["model_ratio"]),
            "remaining_gap_in_sum_of_printed_error_bars_box": rounded(box)
        },
        "unmeasured_angle_gated_example_eV": {
            "stopped_both_centers": rounded(r1+r2),
            "finite_retention_backward_forward": [rounded(value) for value in centers],
            "predicted_signed_contrast": rounded(centers[1]-centers[0]),
            "randomized_angle_labels_contrast": 0.0
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode()
    path = HERE / "results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("2352 result mismatch")
    else:
        with path.open("xb") as output:
            output.write(payload)
    print("2352", hashlib.sha256(payload).hexdigest()[:12])
