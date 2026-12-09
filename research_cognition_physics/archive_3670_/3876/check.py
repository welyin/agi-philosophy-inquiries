"""Virgo shift: reproduce the held-out quadrature and the line identifiability check."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def variance(db):
    return 10 ** (db / 10)


def calibrate(sqz_db, asqz_db):
    low, high = variance(sqz_db), variance(asqz_db)
    effective = (1 - low) * (high - 1) / (high + low - 2)
    assert 0 < effective <= 1
    return effective


def predict(effective, asqz_db):
    excess = variance(asqz_db) - 1
    return 10 * math.log10(1 - effective * excess / (excess + effective))


def calculate(data):
    rows = data["may"]["rows"]
    complete = [r for r in rows if r["asqz_gps"] is not None]
    train, *held = complete
    assert len(complete) == 3 and train["pump_mW"] == 2.8
    scale = calibrate(train["sqz_dB"], train["asqz_dB"])
    half_step = data["may"]["numeric_rounding_half_step_dB"]
    replay, errors = [], []
    for r in held:
        prediction = predict(scale, r["asqz_dB"])
        residual = prediction - r["sqz_dB"]
        # The reduced model is monotone in each datum on these intervals.
        corner_bias = []
        for dl, dh, da, ds in itertools.product((-half_step, half_step), repeat=4):
            q = calibrate(train["sqz_dB"] + dl, train["asqz_dB"] + dh)
            corner_bias.append(predict(q, r["asqz_dB"] + da) - r["sqz_dB"] - ds)
        replay.append({"pump_mW": r["pump_mW"], "predicted_sqz_dB": prediction,
                       "observed_sqz_dB": r["sqz_dB"], "pred_minus_obs_dB": residual,
                       "rounding_only_residual_range_dB": [min(corner_bias), max(corner_bias)]})
        errors.append(residual)
    query = data["coverage"]["json"]
    assert query["segments"] == [] and query["end"] - query["start"] == 12610
    for r in complete:
        assert query["start"] <= r["shot_gps"] < r["sqz_gps"] < r["asqz_gps"] < r["end_gps"] <= query["end"]
    # A broadband noise witness measures a sum, not the complex gain at one line.
    frac = data["identifiability_example"]["assumed_line_fraction"]
    var_ratio = variance(data["feb"]["low_band_variance_dB_approx"])
    two_cases = []
    for gain in [1., data["identifiability_example"]["second_gain"]]:
        broad_ratio = (var_ratio - frac * gain**2) / (1 - frac)
        assert broad_ratio > 0 and math.isclose(frac * gain**2 + (1-frac) * broad_ratio, var_ratio)
        two_cases.append({"line_amplitude_gain": gain, "remaining_noise_variance_ratio": broad_ratio})
    return {"calibration_eta_effective": scale, "held_out": replay,
            "held_out_rms_dB": math.sqrt(sum(d*d for d in errors)/len(errors)),
            "outputs_with_both_300s_windows": len(complete), "available_public_seconds_in_May_scan": 0,
            "dwell_separation_and_second_window_s": [[r["asqz_gps"]-r["sqz_gps"],
                                                      r["end_gps"]-r["asqz_gps"]] for r in complete],
            "february_open_durations_s": [b-a for a,b in data["feb"]["shutter_open_and_close_gps"]],
            "february_low_band_variance_ratio": var_ratio, "example_line_background_degeneracy": two_cases}


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    result = json.loads(json.dumps(calculate(data)), parse_float=lambda x: round(float(x), 9))
    path = HERE / "results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        assert result == json.loads(path.read_text(encoding="utf-8")), "results differ"
    print("3876 OK | 3 complete phase pairs | 2 higher-power holdouts | empty public segment verified from snapshot")


if __name__ == "__main__":
    main()
