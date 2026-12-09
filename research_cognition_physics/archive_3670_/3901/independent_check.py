"""Same-fork optical/current holdout and sensitivity to a parallel loss port."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def terminal_readout(f_khz, displacement_nm):
    """Sum of the two signed velocities, in the electrode convention (m/s)."""
    return 2 * math.pi * f_khz * 1e-6 * sum(displacement_nm)


def models(balanced, loaded):
    f0, i0, x0, y0 = balanced
    f1, i1, x1, y1 = loaded
    v0, v1 = terminal_readout(f0, [x0, y0]), terminal_readout(f1, [x1, y1])
    assert v0 > v1 > 0
    # One microcoulomb per metre times one metre per second is 1000 nA.
    alpha = i0 / (1000 * v0)
    prediction = 1000 * alpha * v1
    common_alpha = (i0 - i1) / (1000 * (v0 - v1))
    leak = i0 - common_alpha * 1000 * v0
    assert np.allclose(common_alpha * 1000 * np.array([v0, v1]) + leak, [i0, i1])
    return {
        "calibrated_alpha_uC_m": alpha,
        "predicted_loaded_current_nA": prediction,
        "loaded_observed_minus_predicted_nA": i1 - prediction,
        "two_point_common_shunt_alpha_uC_m": common_alpha,
        "two_point_common_shunt_current_nA": leak,
        "two_point_fractional_input_error_amplification_for_velocity_difference": (v0 + v1) / (v0 - v1)
    }


def make_row(row):
    return [row["frequency_kHz"], row["inphase_current_nA"], *row["interferometric_A_B_nm"]]


def run(cfg):
    b, u = make_row(cfg["balanced"]), make_row(cfg["loaded"])
    result = models(b, u)
    drive = cfg["drive_rms_V"]
    current = result["predicted_loaded_current_nA"]
    leak = result["two_point_common_shunt_current_nA"]
    result.update({
        "loaded_current_relative_shortfall": (u[1] - current) / u[1],
        "sum_amplitude_from_loaded_current_nm": sum(u[2:]) * u[1] / current,
        "measured_loaded_sum_nm": sum(u[2:]),
        "conditional_loaded_observed_input_pW": 1e3 * drive * u[1],
        "conditional_loaded_predicted_input_pW": 1e3 * drive * current,
        "conditional_loaded_input_fJ_per_cycle_observed_predicted": [1e3 * drive * i / u[0] for i in (u[1], current)],
        "conditional_common_shunt_uS": leak * 1e-3 / drive,
        "common_shunt_fraction_of_loaded_input": leak / u[1],
        "conditional_quadrature_current_nA_from_tableII_Cp": [
            2 * math.pi * f * cfg["table_II_Cp_pF"] * drive for f in (b[0], u[0])
        ],
        "author_Eq9_minus_optical_A_B_nm": (np.array(cfg["published_loaded_amplitudes_from_eq9_nm"]) - u[2:]).tolist()
    })
    assert abs((result["conditional_loaded_observed_input_pW"] / u[0]) -
               result["conditional_loaded_input_fJ_per_cycle_observed_predicted"][0]) < 1e-10
    precision = cfg["table_IV_last_printed_half_digits"]
    w = [precision["frequency_kHz"], precision["current_nA"]] + [precision["each_displacement_nm"]] * 2
    center = np.array(b + u)
    boxes = []
    for signs in itertools.product([-1, 1], repeat=8):
        corner = center + np.array(signs) * (w + w)
        boxes.append(models(corner[:4], corner[4:]))
    result["table_rounding_corner_ranges"] = {
        key: [min(row[key] for row in boxes), max(row[key] for row in boxes)]
        for key in ["loaded_observed_minus_predicted_nA", "two_point_common_shunt_alpha_uC_m", "two_point_common_shunt_current_nA"]
    }
    # A conjugate port has a blind antisymmetric displacement, independently of calibration.
    v = np.array(u[2:])
    same_port = v + np.array([2.0, -2.0])
    assert np.isclose(terminal_readout(u[0], v), terminal_readout(u[0], same_port))
    result["same_current_example_A_B_nm"] = same_port.tolist()
    return result


def main():
    parser = argparse.ArgumentParser()
    choices = parser.add_mutually_exclusive_group(required=True)
    choices.add_argument("--write", action="store_true")
    choices.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
    numbers = json.loads(json.dumps(run(cfg)), parse_float=lambda x: round(float(x), 10))
    fixed = HERE / "independent_results.json"
    if args.write:
        fixed.write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
    else:
        assert json.loads(fixed.read_text(encoding="utf-8")) == numbers
    print("3901 independent optical displacement and current holdout verified")


if __name__ == "__main__":
    main()
