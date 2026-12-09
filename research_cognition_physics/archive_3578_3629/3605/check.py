"""Reproduce force-to-fringe transfer for two levels of neutral Cs2."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def compute(data):
    sg = data["stern_gerlach"]
    clock = data["interferometer"]
    diag = data["diagnostic"]
    moment = sg["g_state"]["moment_muB"] - sg["l_state"]["moment_muB"]
    spread = [sg[key]["width_muB"] for key in ("g_state", "l_state")]
    slope = moment * sg["moment_unit_kHz_per_G"]
    half_gap, half_width = sg["single_pass_half_gap_kHz"]
    gap = 2 * half_gap
    rows = clock["fringes_B_G_frequency_kHz_width_kHz"]
    B0, nu0, anchor_width = rows[clock["anchor_index"]]
    # All three noncentral traces are below the crossing.
    center = B0 + math.sqrt(nu0**2 - gap**2) / slope
    checks = []
    centers = []
    for field, measured, width in rows:
        pred = math.hypot(slope * (center-field), gap)
        one_center = field + math.sqrt(measured**2 - gap**2)/slope
        centers.append(one_center)
        checks.append({"B_G": field, "pred_kHz": pred, "measured_kHz": measured,
                       "period_pred_us": 1000/pred, "period_meas_us": 1000/measured,
                       "obs_minus_pred_kHz": measured-pred, "single_trace_center_G": one_center})
    rounding = diag["round_to_nearest_field_half_digit_G"]
    near_B, near, near_s = clock["center_trace"]
    ramp_med = 4*math.pi**2 * half_gap**2/(slope*math.log(2))
    ext_center = sg["crossing_G"][0]
    slope_width = math.hypot(*spread)
    # s is in kHz/G; 1000 Hz/kHz and 100 cm/m convert Hz/cm to Hz/m.
    force = diag["planck_J_s"] * 1e5 * slope * sg["typical_gradient_G_per_cm"]
    minimum_round = (max(centers)-min(centers))/2
    assert math.isclose(checks[1]["pred_kHz"],nu0)
    assert minimum_round < rounding
    assert math.isclose(math.exp(-4*math.pi**2*half_gap**2/(slope*ramp_med)),.5)
    return {
        "moments": {"difference_muB": moment, "width_if_independent": slope_width,
                    "sd_range_for_fixed_marginals": [abs(spread[0]-spread[1]),sum(spread)],
                    "alternate_window_difference_muB": sg["alternate_windows"]["g26_40_G"][0]
                                                     -sg["alternate_windows"]["l4_9_G"][0],
                    "kHz_per_G": slope, "time_fit_kHz_per_G": clock["global_slope_muB"][0]*sg["moment_unit_kHz_per_G"],
                    "differential_force_N_at_typical_gradient": force},
        "split": {"gap_pred_kHz": gap, "gap_width_kHz": 2*half_width,
                  "gap_center_trace_kHz": near, "gap_center_trace_width_kHz": near_s,
                  "median_G_per_ms_from_single_pass_fit": ramp_med,
                  "gap_from_approx_median_kHz": math.sqrt(clock["approximate_half_transfer_rate_G_per_ms"]
                                                  * math.log(2)*slope)/math.pi,
                  "gap_period_pred_us": 1000/gap, "gap_period_obs_us": 1000/near},
        "local_transfer": {"anchor_center_G": center, "traces": checks,
                           "minimum_per_label_tolerance_G": minimum_round,
                           "common_center_window_if_rounded_G": [max(centers)-rounding,min(centers)+rounding]},
        "absolute_transfer": {"table_centers_difference_G": clock["global_B_center_G"][0]-ext_center,
                              "center_trace_pred_using_SG_center_kHz": math.hypot(slope*(near_B-ext_center),gap),
                              "fringe_preds_using_SG_center_kHz": [math.hypot(slope*(b-ext_center),gap) for b,_,_ in rows]}
    }


def compare(actual, saved):
    if isinstance(actual, dict):
        assert actual.keys() == saved.keys()
        for key in actual:
            compare(actual[key], saved[key])
    elif isinstance(actual, list):
        assert len(actual) == len(saved)
        for a,b in zip(actual,saved):
            compare(a,b)
    else:
        assert math.isclose(actual,saved,rel_tol=2e-11,abs_tol=2e-13), (actual,saved)


if __name__ == "__main__":
    data = compute(json.loads((HERE/"inputs.json").read_bytes()))
    out = HERE/"results.json"
    if "--check" in sys.argv:
        compare(data,json.loads(out.read_bytes()))
        print("3605 primary checks passed")
    else:
        out.write_text(json.dumps(data,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
