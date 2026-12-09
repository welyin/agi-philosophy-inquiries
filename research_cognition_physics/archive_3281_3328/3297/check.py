"""Test a held-out microwave port reversal against reported power slopes."""
import argparse
import json
from itertools import combinations
from math import isclose, sqrt
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent


def summarize_spectrum(chain):
    resonances = chain["cap_resonances_GHz"]
    spacings = [hi - lo for lo, hi in zip(resonances, resonances[1:])]
    plasma = sqrt(8 * chain["estimated_EJ_over_h_GHz_from_junction_resistance"]
                  * chain["estimated_EC_over_h_GHz_from_junction_area_and_specific_capacitance"])
    cutoff = chain["reported_cutoff_approx_GHz"]
    return {
        "independent_plasma_scale_GHz": plasma,
        "reported_approx_cutoff_GHz": cutoff,
        "nominal_relative_difference_to_rounded_cutoff": (plasma - cutoff) / cutoff,
        "cap_measured_gaps_GHz": spacings,
        "equally_spaced_mode8_prediction_from_first_two_GHz": resonances[0] + 7 * spacings[0],
        "cap_mode8_measured_GHz": resonances[-1],
        "cap_minus_inline_mode3_GHz": resonances[2] - chain["inline_mode3_fit_GHz"],
        "cap_mode4_minus_inline_drive_tone_GHz": resonances[3] - chain["inline_mode4_probe_frequency_GHz"],
    }


def analyze(cfg):
    spec = cfg["slopes"]
    modes = spec["modes"]
    x = spec["X_probe_row_pump_column"]
    ref = modes.index(cfg["protocol"]["reference_mode"])
    assert ref == 0 and sorted(modes) == modes and all(len(row) == len(modes) for row in x)
    gains = [x[ref][i] / x[i][ref] for i in range(len(modes))]
    off = spec["fit_relative_spread_offdiagonal"]
    diag = spec["fit_relative_spread_diagonal"]
    pred_low = (1 - off) ** 3 / (1 + off) ** 2
    pred_high = (1 + off) ** 3 / (1 - off) ** 2
    heldout, overlaps = [], []
    for i, j in combinations(range(len(modes)), 2):
        h = 0.5 * sqrt(x[i][j] * x[j][i] / (x[i][i] * x[j][j]))
        overlaps.append({
            "modes": [modes[i], modes[j]],
            "normalized_overlap_from_central_values": h,
            "independent_fit_spread_box": [h * (1 - off) / (1 + diag), h * (1 + off) / (1 - diag)],
        })
        if i == ref:
            continue
        pred = x[i][j] * gains[i] / gains[j]
        measured = x[j][i]
        low, high = pred * pred_low, pred * pred_high
        heldout.append({
            "probe_mode": modes[j], "pump_mode": modes[i],
            "predicted_MHz_per_uW": pred, "reported_MHz_per_uW": measured,
            "relative_error_signed": pred / measured - 1,
            "relative_error_without_gain_correction": x[i][j] / measured - 1,
            "prediction_fit_spread_box": [low, high],
            "overlaps_readout_fit_spread_box": low <= measured * (1 + off) and high >= measured * (1 - off),
        })
    assert len(heldout) == 15 and len(overlaps) == 21
    assert isclose(next(p for p in heldout if p["probe_mode"] == 7 and p["pump_mode"] == 4)
                   ["predicted_MHz_per_uW"], 232.63694, abs_tol=0.001)
    assert next(p for p in overlaps if p["modes"] == [6, 8])["independent_fit_spread_box"][1] < 0.64
    return {
        "spectrum": summarize_spectrum(cfg["chain"]),
        "gain_ratios_bj_over_bref": dict(zip(map(str, modes), gains)),
        "reverse_port_predictions": heldout,
        "mean_absolute_relative_error": mean(abs(p["relative_error_signed"]) for p in heldout),
        "maximum_absolute_relative_error": max(abs(p["relative_error_signed"]) for p in heldout),
        "mean_absolute_relative_error_without_gain_correction":
            mean(abs(p["relative_error_without_gain_correction"]) for p in heldout),
        "overlaps_under_fit_spread_boxes": sum(p["overlaps_readout_fit_spread_box"] for p in heldout),
        "pairwise_local_intensity_overlaps": overlaps,
        "central_overlap_count_above_one": sum(p["normalized_overlap_from_central_values"] > 1 for p in overlaps),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", "--check", action="store_true", help="Check results.json without rewriting it")
    args = parser.parse_args()
    result = analyze(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    result_file = HERE / "results.json"
    if args.verify:
        assert result == json.loads(result_file.read_text(encoding="utf-8"))
    else:
        result_file.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Checked 15 held-out port reversals; mean absolute relative error {result['mean_absolute_relative_error']:.4%}.")
