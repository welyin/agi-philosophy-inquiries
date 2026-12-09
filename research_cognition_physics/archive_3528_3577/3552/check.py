"""Dual-source acoustic checks. Use --check to compare to the archived numbers."""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
GAP_ZERO = math.pi * math.exp(-0.5772156649015329)


def root(function, low, high):
    left = function(low)
    assert left * function(high) <= 0
    for _ in range(53):
        mid = (low + high) / 2
        if left * function(mid) > 0:
            low = mid
        else:
            high = mid
    return (low + high) / 2


class BCS:
    """d=Delta/(k_B T_c). The transformed thermal integral decays exponentially."""

    def __init__(self, order):
        nodes, weights = np.polynomial.legendre.leggauss(order)
        self.cosh_u = np.cosh(6 * (1 + nodes))
        self.weights = 6 * weights

    def equation(self, d, temperature):
        thermal = np.exp(-d * self.cosh_u / temperature)
        return math.log(d / GAP_ZERO) + 2 * self.weights @ (thermal / (1 + thermal))

    def square(self, temperature):
        d = root(lambda value: self.equation(value, temperature), 0.03, GAP_ZERO)
        return d * d

    def temperature(self, square):
        return root(lambda value: self.equation(math.sqrt(square), value), 0.1, 0.95)


def gradient_norms():
    # With q along z, the longitudinal contraction of each normalised STF tensor.
    x, y, z = np.eye(3)
    def sym(a, b):
        return (np.outer(a, b) + np.outer(b, a)) / math.sqrt(2)
    tensors = [(3 * np.outer(z, z) - np.eye(3)) / math.sqrt(6),
               sym(x, z), sym(y, z), sym(x, y),
               (np.outer(x, x) - np.outer(y, y)) / math.sqrt(2)]
    assert np.allclose([[np.sum(a * b) for b in tensors] for a in tensors], np.eye(5))
    return [float(np.linalg.norm(a @ z) ** 2) for a in tensors]


def crossed(inputs, bcs):
    fs, fp = inputs["signal_pump_MHz"]
    total = fs + fp
    k2_lo, k2_hi = (fs - fp) ** 2, total ** 2
    k2_cross = fs * fs + fp * fp
    parallel = inputs["parallel_m0_T_over_Tc"]
    antiparallel = inputs["antiparallel_m0_T_over_Tc"]
    sound = inputs["normal_sound_m_per_s"] * inputs["superfluid_to_normal_sound_approx"]
    v_fermi = inputs["fermi_m_per_s"]
    cb2 = inputs["weak_zero_T_cb_squared_over_vF_squared"] * v_fermi ** 2

    def predict(t_high_q, t_low_q):
        y_high, y_low = bcs.square(t_high_q), bcs.square(t_low_q)
        slope = (y_high - y_low) / (k2_hi - k2_lo)
        intercept = y_low - slope * k2_lo
        gap_scale = total ** 2 / intercept
        v0_sq_over_sound_sq = -slope * gap_scale
        def line(angle_deg, abs_m):
            k2 = k2_cross + 2 * fs * fp * math.cos(math.radians(angle_deg))
            vm_sq_over_sound_sq = v0_sq_over_sound_sq - abs_m ** 2 * cb2 / (6 * sound ** 2)
            return bcs.temperature((total ** 2 - vm_sq_over_sound_sq * k2) / gap_scale)
        return (v0_sq_over_sound_sq, gap_scale, line)

    v0sq, scale, line = predict(parallel, antiparallel)
    reference = inputs["held_out_perpendicular_m0_T_over_Tc"]
    gap = line(90, 0) - line(90, 2)
    momenta = {str(angle): 2 * math.pi * 1e6 * math.sqrt(k2) / sound
               for angle, k2 in [(0, k2_hi), (90, k2_cross), (180, k2_lo)]}
    assert math.isclose(line(0, 0), parallel, abs_tol=1e-12)
    assert math.isclose(line(180, 0), antiparallel, abs_tol=1e-12)
    # The thermometer anchor moves all temperatures together. Report sensitivity
    # of the residual to the common offset and to the relative calibration peak.
    bounds = []
    for shift, delta in itertools.product([-1, 0, 1], repeat=2):
        drift = shift * inputs["parallel_common_temperature_scale_error"]
        error = delta * inputs["peak_relative_error"]
        conditional_line = predict(parallel + drift, antiparallel + drift + error)[2]
        bounds.append(conditional_line(90, 0) - (reference + drift))
    return {
        "total_MHz": total,
        "momentum_angular_per_m_approx_by_angle": momenta,
        "gap_scale_squared_MHz2": scale,
        "v0_over_sound_squared": v0sq,
        "v0_m_per_s_approx": sound * math.sqrt(v0sq),
        "m0_local_group_speed_m_per_s_estimate": {
            angle: sound ** 2 * v0sq * momentum / (2 * math.pi * total * 1e6)
            for angle, momentum in momenta.items()},
        "crossed_T_over_Tc_m0_m1_m2": [line(90, m) for m in [0, 1, 2]],
        "predicted_minus_observed_crossed_m0": line(90, 0) - reference,
        "crossed_m0_residual_sensitivity_range_before_read_error": [min(bounds), max(bounds)],
        "predicted_crossed_m0_minus_m2": gap,
        "observed_crossed_m0_minus_m2": inputs["direct_paired_gap_T_over_Tc"],
        "unmeasured_m0_by_degrees": {str(a): line(a, 0) for a in [60, 120]},
        "observed_crossed_height_over_estimate": inputs["crossed_abs_m2_height_observed_per_cm_approx"]
            / inputs["crossed_abs_m2_height_predicted_per_cm_approx"],
        "gap_squared_curvature_diagnostic": (
            (bcs.square(reference) - bcs.square(antiparallel))
            / (bcs.square(parallel) - bcs.square(antiparallel)) - 0.5)
    }


def equal_energy(inputs, bcs, speed_error):
    fs, fp = inputs["calibration_signal_pump_MHz"]
    gs, gp = inputs["held_out_signal_pump_MHz"]
    assert math.isclose(fs + fp, gs + gp)
    ratio = gs * gp / (fs * fp)
    main = inputs["calibration_main_T_over_Tc"]
    split = inputs["calibration_main_minus_satellite"]
    def transfer(t, difference, multiplier=1.0):
        y = bcs.square(t)
        return t - bcs.temperature(y + ratio * multiplier * (bcs.square(t - difference) - y))
    widths = []
    for sign_t, sign_gap in itertools.product([-1, 1], repeat=2):
        t = main + sign_t * inputs["calibration_main_table_error"]
        gap = split + sign_gap * inputs["calibration_difference_error"]
        widths.append(transfer(t, gap))
    factor = ((1 + speed_error) / (1 - speed_error)) ** 2
    return {
        "frequency_both_MHz": fs + fp,
        "signed_counter_momentum_c_over_2pi_MHz": [fs - fp, gs - gp],
        "gap_square_transfer_ratio": ratio,
        "predicted_main_minus_satellite": transfer(main, split),
        "held_out_main_minus_satellite": inputs["held_out_main_minus_satellite"],
        "calibration_rectangle_prediction_range": [min(widths), max(widths)],
        "speed_sensitivity_at_shared_main_temperature": [
            transfer(main, split, 1 / factor), transfer(main, split, factor)],
        "predicted_counterpropagating_T_over_Tc": main - transfer(main, split),
        "observed_counterpropagating_T_over_Tc_from_centers": inputs["held_out_main_T_over_Tc"]
            - inputs["held_out_main_minus_satellite"],
        "single_carrier_product_to_dual_center_split_ratio_observed":
            inputs["held_out_main_minus_satellite"] / split
    }


def run(inputs, order):
    bcs = BCS(order)
    return {"normalized_STF_longitudinal_weights": gradient_norms(),
            "zero_bar": crossed(inputs["zero_bar"], bcs),
            "two_point_seven_bar": equal_energy(inputs["two_point_seven_bar"], bcs,
                inputs["sensitivity_only"]["per_frequency_fractional_sound_speed"])}


def matches(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    result = run(data, 96)
    assert matches(run(data, 64), result)
    output = HERE / "results.json"
    if args.check:
        assert matches(json.loads(output.read_text(encoding="utf-8")), result)
        print("3552 OK")
    else:
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
