"""Finite-window signed-drive design at the reported Virgo shutter/scan times."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def calculate(data):
    plan = data["design"]
    half = plan["duration_per_sign_s"]
    guard = plan["guard_each_end_s"]
    target = plan["target_gain_change"] / plan["z_threshold"]
    cycles = float(plan["candidate_frequency_Hz"] * half)
    assert cycles.is_integer()

    def paired_time(span):
        return 2 * half * (max(0, span - 2 * guard) // (2 * half))

    def uncertainty(time_a, time_b, relative_psd=1):
        variance_coefficient = 1 / time_a + relative_psd / time_b
        inverse_time = 1 / time_a + 1 / time_b
        nu = plan["proportional_source_noise_ASD_sqrt_s"]
        floor = nu * math.sqrt(inverse_time)
        denom = target**2 - floor**2
        return {
            "unit_drive_sigma_gain_contrast_white": math.sqrt(variance_coefficient),
            "necessary_drive_A_over_sqrt_S0_sqrtHz_no_excess": math.sqrt(variance_coefficient) / target,
            "largest_allowable_source_noise_sqrt_s_strict": target / math.sqrt(inverse_time),
            "sigma_gain_floor_for_test_source_noise": floor,
            "necessary_drive_with_test_source_noise_sqrtHz": (
                math.sqrt(variance_coefficient / denom) if denom > 0 else None)
        }

    feb = data["february"]
    edges = feb["shutter_edges_gps"]
    durations = [b-a for a, b in zip(edges, edges[1:])]
    paired = [paired_time(t) for t in durations]
    on = paired[0] + paired[2]
    off = paired[1]
    low_ratio = 10**(feb["low_reported_dB_approx"] / 10)
    line_fraction = plan["illustrative_cal_line_off_bandpower_fraction"]
    line_growth = math.sqrt(1 + (low_ratio - 1) / line_fraction)
    assert math.isclose((1-line_fraction) + line_fraction*line_growth**2, low_ratio)
    sum_information = sum(paired[i] / low_ratio for i in (0, 2))
    assert math.isclose(1 / sum_information, low_ratio / on)
    # A nuisance phasor may differ between pairs. Differencing two opposite
    # tags in each pair eliminates it before inverse-variance averaging.
    group_estimates = {"open": [], "closed": []}
    for i, time in enumerate(paired):
        state = feb["new_state"][i]
        variance = low_ratio if state == "open" else 1
        gain = 1.1 if state == "open" else 1.0
        for j in range(time // (2 * half)):
            nuisance = 1 + 0.24 * i + 0.03 * j
            estimate = ((nuisance + gain) - (nuisance - gain)) / 2
            group_estimates[state].append((estimate, (2 * half) / variance))
    fitted = {s: sum(g*w for g, w in rows) / sum(w for _, w in rows)
              for s, rows in group_estimates.items()}
    assert math.isclose(fitted["open"] - fitted["closed"], 0.10, abs_tol=1e-13)

    may = data["may"]
    plateau = may["nominal_squeeze_plateau_s"]
    may_results = []
    for power, shot, scan, sqz, asqz, end in may["rows_shot_scan_sqz_asqz_end_gps"]:
        baseline = scan - shot
        sqz_s = min(plateau, asqz-sqz) if asqz is not None else plateau
        asqz_s = min(plateau, end-asqz) if end is not None else None
        shot_used, sqz_used = paired_time(baseline), paired_time(sqz_s)
        asqz_used = None if asqz_s is None else paired_time(asqz_s)
        may_results.append({
            "pump_mW": power, "logged_baseline_span_s": baseline,
            "bounded_or_nominal_sqz_s": sqz_s, "bounded_or_nominal_asqz_s": asqz_s,
            "paired_ref_sqz_asqz_s": [shot_used,sqz_used,asqz_used],
            "sqz_span_supported_by_later_edge": asqz is not None,
            "sqz_minus_ref_equal_low_PSD_design": uncertainty(shot_used, sqz_used),
            "asqz_minus_sqz_equal_low_PSD_design": (
                None if asqz_used is None else uncertainty(sqz_used, asqz_used))
        })
    return {
        "February": {
            "bounded_durations_s": durations, "paired_time_s": paired, "on_off_s": [on, off],
            "relative_low_and_high_bandpower": [low_ratio, 10**(feb["high_reported_dB_approx"]/10)],
            "calibration_line_amplitude_ratio_to_explain_low_change_alone": line_growth,
            "on_minus_off_design": uncertainty(off, on, low_ratio)
        },
        "May": may_results
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    inputs = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    result = calculate(inputs)
    saved = HERE/"independent_results.json"
    if options.check:
        assert json.loads(saved.read_text(encoding="utf-8")) == result
        print("3876 signed-window independent checks passed")
    else:
        saved.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
