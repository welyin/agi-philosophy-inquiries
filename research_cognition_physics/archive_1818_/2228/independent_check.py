"""Reproduce the signed optical current-balance checks from the printed Table 1."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path


RESULT = Path(__file__).with_name("independent_results.json")
SETPOINT_V = (1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5)
TOP_MV = (80, 207, 301, 369, 477, 524, 549, 610)
BOTTOM_MV = (66, 147, 257, 352, 440, 494, 542, 563)


def rounded(value):
    return float(format(value, ".12g"))


def ratio_threshold():
    candidates = []
    for i, (u, v) in enumerate(zip(TOP_MV, BOTTOM_MV)):
        for j, (w, z) in enumerate(zip(TOP_MV, BOTTOM_MV)):
            candidates.append((Fraction(u*z - w*v, u + v + w + z), i, j))
    error, i, j = max(candidates)
    assert error < min(BOTTOM_MV)
    intervals = [((u-error)/(v+error), (u+error)/(v-error))
                 for u, v in zip(TOP_MV, BOTTOM_MV)]
    common = max(lo for lo, _ in intervals)
    assert common == min(hi for _, hi in intervals)
    assert i == 1 and j == 6
    return {
        "uniform_independent_absolute_correction_mV_fraction": str(error),
        "uniform_independent_absolute_correction_mV": rounded(error),
        "exactly_attainable_ratio": rounded(common),
        "extremal_settings_V": [SETPOINT_V[i], SETPOINT_V[j]],
        "top_prediction_at_second_mV_using_first_ratio":
            rounded(TOP_MV[i] * BOTTOM_MV[j] / BOTTOM_MV[i]),
        "top_observed_at_second_mV": TOP_MV[j],
    }


def calculate():
    gain = 0.15 * 90e-9 / 1e-3
    assert math.isclose(gain, 0.135 * 100e-6)
    resistance = 60200
    pn_per_mv = gain * 1e9 / resistance
    signed_channels = [(u * pn_per_mv, -v * pn_per_mv)
                       for u, v in zip(TOP_MV, BOTTOM_MV)]
    odd_even = [((up-down)/2, (up+down)/2) for up, down in signed_channels]
    odd_peak, even_peak = odd_even[-1]
    models = []
    for (up, down), (odd, even) in zip(signed_channels, odd_even):
        split = 4 * even / even_peak
        direct = odd - split
        heat_up, heat_down = even + split, even - split
        assert min(direct, heat_up, heat_down) > 0
        assert math.isclose(direct + heat_up, up)
        assert math.isclose(-direct + heat_down, down)
        models.append([rounded(x) for x in (odd, even, direct, heat_up, heat_down)])
    # J/(m s) expressed as pN when input power is in mW.
    c = 299792458
    source_mW = 45.71
    overlap = 0.75
    absorptance, reflectance, direction = 0.001, 0.99, 1.78
    factor = absorptance + direction * reflectance
    photons_per_s = source_mW * 1e-3 * 1310e-9 / (6.62607015e-34*c)
    direct_mW = c * odd_peak * 1e-9 / factor
    fast_difference = -4 * math.expm1(-0.1) / 0.1
    return {
        "source": "Pruchnik et al., Sci Rep 13, 466 (2023), Table 1 and Eqs. 4,5,8,9",
        "doi": "10.1038/s41598-022-27369-3",
        "measured_setpoint_V": list(SETPOINT_V),
        "top_feedback_mV": list(TOP_MV),
        "bottom_feedback_mV_magnitudes": list(BOTTOM_MV),
        "mechanical_gain_microN_per_A": rounded(gain*1e6),
        "pN_per_mV": rounded(pn_per_mv),
        "all_rows_pN_columns": ["signed_odd", "signed_even", "model_B_direct",
                               "model_B_heat_top", "model_B_heat_bottom"],
        "all_rows_pN": models,
        "fixed_side_gain_test": ratio_threshold(),
        "five_volt_account": {
            "source_mW": source_mW,
            "source_photons_per_second_at_nominal_1310nm": rounded(photons_per_s),
            "rectangular_500ms_source_energy_J": source_mW*0.0005,
            "intercepted_mW_with_nominal_overlap": rounded(source_mW*overlap),
            "ideal_normal_force_pN_with_printed_factors":
                rounded(source_mW*overlap*factor/c*1e9),
            "Eq5_left_side_with_its_rounded_inputs_mW": rounded(3e8*132e-9/factor),
            "Eq5_printed_right_side_mW": 25.2,
            "Table1_derived_last_cell_mW": 28.59,
            "inferred_optical_mW_if_symmetric_optics_and_heat": rounded(direct_mW),
            "required_overlap_with_printed_direction_if_symmetric":
                rounded(direct_mW/source_mW),
            "required_direction_with_printed_overlap_if_symmetric":
                rounded((odd_peak*c*1e-9/(source_mW*overlap)-absorptance)/reflectance),
            "feedback_resistive_power_in_lever_alone_microW_top_bottom":
                [rounded(4200*(u/1000/resistance)**2*1e6) for u in (610, 563)],
        },
        "proposed_same_device_time_gate": {
            "maximum_duration_in_minimum_thermal_time": 0.1,
            "steady_state_direct_force_difference_pN": 4,
            "minimum_predicted_short_gate_mean_difference_pN": rounded(fast_difference),
            "equal_error_halfwidth_for_touching_prediction_intervals_pN":
                rounded(fast_difference/2),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rendered = json.dumps(calculate(), indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if RESULT.read_text(encoding="utf-8") != rendered:
            raise SystemExit("mismatch: independent_results.json")
    else:
        RESULT.write_text(rendered, encoding="utf-8", newline="\n")
    print("2228 independent", hashlib.sha256(rendered.encode()).hexdigest()[:12])
