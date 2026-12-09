"""Cross-event earthquake stack gains and delay identifiability, using published tabulations."""

import argparse
import json
import math
from pathlib import Path


def delay_bound(distance_km, fmax_hz, inverse_speed_difference_s_km):
    delay = abs(distance_km * inverse_speed_difference_s_km)
    phase = 2 * math.pi * fmax_hz * delay
    norm_bound = 2 * math.sin(min(math.pi, phase) / 2)
    return {"delay_s": delay, "phase_rad": phase, "relative_norm_upper": norm_bound,
            "required_waveform_snr_for_one_norm_unit": 1 / norm_bound}


def calculate():
    # Vallee & Juhel 2019, Table 1 and text sections 4.2.2, 4.3.2, 5.1.
    ak_data, ak_expected, ak_snr = .37, .39, 9.
    cl_data, cl_expected, cl_snr = 1.4, 1.3, 6.7
    ak_sd = ak_data / ak_snr
    cl_sd = cl_data / cl_snr
    calibration = ak_data / ak_expected
    calibration_box = [(ak_data + s*ak_sd) / ak_expected for s in (-1, 1)]
    cl_pred = cl_expected * calibration
    cl_weighted_model, cl_weighted_data = 8.2, 7.6
    measured_box = [cl_data - cl_sd, cl_data + cl_sd]
    predicted_box = [cl_expected * a for a in calibration_box]
    assert min(predicted_box[1], measured_box[1]) > max(predicted_box[0], measured_box[0])
    speed = 299792.458
    magnitude_proxy = ak_data * 1.91e22 / 1.07e21
    return {
        "source_doi": "10.1029/2018JB017130",
        "Alaska_sensors_retained_and_subset": [262, 94],
        "Alaska_optimal_SNR_all_and_subset": [7.4, 10.],
        "Alaska_simple_model_observed_snr": [ak_expected, ak_data, ak_snr],
        "SCARDEC_moment_Nm_Alaska_Maule": [1.07e21, 1.91e22],
        "common_gain": calibration, "Alaska_simple_pre_event_rms_nm_s2": ak_sd,
        "common_gain_one_background_unit_box": calibration_box,
        "Maule_simple_sensor_count": 8, "Maule_simple_original_model_observed_snr": [
            cl_expected, cl_data, cl_snr],
        "Maule_simple_prediction_nm_s2": cl_pred,
        "Maule_pred_one_Alaska_background_unit_box": predicted_box,
        "Maule_observed_one_background_unit_box": measured_box,
        "Maule_residual_in_local_background_units": (cl_data - cl_pred)/cl_sd,
        "Maule_optimal_sensors_stations": [31, 29],
        "Maule_all_model_snr_observed_snr": [cl_weighted_model, cl_weighted_data],
        "Maule_all_cross_prediction_snr": cl_weighted_model * calibration,
        "total_moment_only_prediction_nm_s2": magnitude_proxy,
        "Okhotsk_noisy_and_quiet_single_sensor_SNR_at_2_nm_s2": [2/.9, 2/.2],
        "2000_km_30mHz_c_vs_infinite": delay_bound(2000, .03, 1/speed),
        "2000_km_30mHz_c_vs_one_tenth_c": delay_bound(2000, .03, 9/speed),
    }


def agree(x, y):
    if isinstance(x, dict):
        return isinstance(y, dict) and x.keys() == y.keys() and all(agree(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return isinstance(y, list) and len(x) == len(y) and all(agree(a, b) for a, b in zip(x, y))
    if isinstance(x, (float, int)):
        return math.isclose(x, y, rel_tol=3e-13)
    return x == y


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    flags = p.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    args = p.parse_args()
    target = Path(__file__).with_name("independent_results.json")
    values = calculate()
    if args.write:
        target.write_text(json.dumps(values, indent=2) + "\n", encoding="utf8")
    else:
        assert agree(values, json.loads(target.read_text(encoding="utf8")))
    print("3054 independent OK")
