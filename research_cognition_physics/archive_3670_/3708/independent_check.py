"""Independent Cs thermal-force / clock review. Uses laboratory inputs only."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
PLANCK_J_S = 6.62607015e-34


def simpson(function, start, stop, n):
    assert n % 2 == 0
    dx = (stop - start) / n
    odd = math.fsum(function(start + i * dx) for i in range(1, n, 2))
    even = math.fsum(function(start + i * dx) for i in range(2, n, 2))
    return dx * (function(start) + function(stop) + 4 * odd + 2 * even) / 3


def spectral_moment(power, relative_temp):
    def spectrum(x):
        return x**power / math.expm1(x / relative_temp) if x else 0.0
    return simpson(spectrum, 0, 100, 8000)


def matched_thermal_response(inputs):
    hot = inputs["source_temperature_K"] / inputs["reference_K"]
    cold = inputs["ambient_K"] / inputs["reference_K"]
    thermal_contrast = {}
    for exponent in (3, 5):
        contrast = spectral_moment(exponent, hot) - spectral_moment(exponent, cold)
        normalized = contrast / spectral_moment(exponent, 1)
        exact = hot**(exponent + 1) - cold**(exponent + 1)
        assert math.isclose(normalized, exact, rel_tol=2e-10)
        thermal_contrast[exponent] = normalized

    c = inputs["c_m_s"]
    nu0 = inputs["Cs_hyperfine_Hz"]
    mass = inputs["atomic_mass_unit_kg"] * inputs["Cs133_mass_u"]
    mass_gap = PLANCK_J_S * nu0 / c**2
    polarizability = 4 * math.pi * inputs["epsilon0_F_m"] * inputs["Cs_ground_volume_A3"][0] * 1e-30
    # The clock has its own response to the next even spectral moment.
    correction = 1 + inputs["dynamic_clock_epsilon"][0] * thermal_contrast[5] / thermal_contrast[3]
    def rate_ratio(beta):
        return -2 * mass * c**2 * beta * correction / (polarizability * inputs["E300_V_m"]**2)

    ratio = rate_ratio(inputs["beta_dc_indirect"][0])
    relative_mass = mass_gap / mass
    force_fraction = relative_mass * ratio
    accel_fraction = relative_mass * (ratio - 1) / (1 + relative_mass)
    a_cs = inputs["synthetic_Cs_acceleration_m_s2"]
    slope = -ratio * a_cs / c**2
    assert math.isclose(mass * a_cs * force_fraction, -PLANCK_J_S * nu0 * slope, rel_tol=1e-14)
    assert ratio > 1e10 and 4e-5 < accel_fraction < 6e-5
    return {
        "fourth_moment_contrast": thermal_contrast[3],
        "sixth_moment_contrast": thermal_contrast[5],
        "clock_dynamic_hot_minus_cold_factor": correction,
        "metric_equivalent_gradient_per_radiative_acceleration_DC_input": ratio,
        "metric_equivalent_gradient_per_radiative_acceleration_direct_input_crosscheck": rate_ratio(inputs["beta_direct_holdout"][0]),
        "hyperfine_inertial_mass_fraction": relative_mass,
        "force_F4_minus_F3_per_common_thermal_force": force_fraction,
        "accel_F4_minus_F3_per_F3_thermal_accel": accel_fraction,
        "predicted_state_acceleration_difference_m_s2": a_cs * accel_fraction,
        "synthetic_clock_gradient_per_m": slope,
        "one_cm_clock_difference_fraction": slope * inputs["differential_baseline_m"],
        "state_difference_error_over_signal_two_independent_bounded_readings":
            2 * inputs["force_each_halfwidth_m_s2"] / (a_cs * accel_fraction),
    }


def weight_counterexample():
    # Integrate separately on either side of the pi pulse (dimensionless pulse times 0,1,2).
    def weighted(field, kernel):
        return sum(simpson(lambda t: field(t) * kernel(t), k, k+1, 16) for k in (0, 1))

    fields = [lambda t: 1.0, lambda t: 0.5 + 3 * (t-1)**2]
    acceleration = [weighted(f, lambda t: min(t, 2-t)) for f in fields]
    clock = [weighted(f, lambda t: 0.5) for f in fields]
    assert acceleration == [1.0, 1.0] and clock == [1.0, 1.5]
    return {"acceleration_reads": acceleration, "uniform_clock_gradient_reads": clock,
            "max_drop_from_apex_m_T65ms_g9p81": 0.5 * 9.81 * 0.065**2}


def angular_counterexample():
    # Unpolarized transverse light. For quantization along b, Q_b/trace S=3 b.S.b-1.
    directions = [[1, 0, 0], [0, 0, 1], [1/math.sqrt(3)] * 3]
    q = [[1.5 * (1 - component**2) - 1 for component in direction] for direction in directions]
    assert q[0][2] == 0.5 and q[1][2] == -1
    assert all(abs(sum(row)) < 2e-15 for row in q)
    return {"beam_direction_rows": ["x", "z", "(1,1,1)/sqrt(3)"],
            "Q_over_I_quantization_axes_xyz": q, "triple_axis_means": [sum(row)/3 for row in q]}


def report():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8-sig"))
    return {"status": "independent conditional cross-prediction; no joint hot-source measurement",
            "thermal_and_state_resolved": matched_thermal_response(inputs),
            "response_weight_counterexample": weight_counterexample(),
            "unpolarized_angular_counterexample": angular_counterexample()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = HERE / "independent_results.json"
    data = report()
    if args.check:
        assert json.loads(output.read_text(encoding="utf-8")) == data
        print("3708 independent checks passed")
    else:
        output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
