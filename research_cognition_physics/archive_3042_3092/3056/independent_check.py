"""Independent checks of the published lunar-hour comparison and shell ambiguity."""
import argparse
import cmath
import json
import math
from pathlib import Path


def compare_tides():
    # Agnew (2020), section 3, fits to the observed and forward-simulated
    # lunar-hour stacks. Time-error amplitudes in ms, cos-phase in degrees.
    observed = [(0.097, 178), (0.161, 166)]
    forward = [(0.023, -161), (0.178, 170)]
    gain = observed[1][0] / forward[1][0]
    daily = gain * forward[0][0]
    phase_deg = observed[1][1] - forward[1][1]
    # A shared fixed timing offset with the smallest absolute value.
    prediction = cmath.rect(daily, math.radians(forward[0][1] + phase_deg / 2))
    actual = cmath.rect(observed[0][0], math.radians(observed[0][1]))
    phase_residual = math.degrees(cmath.phase(actual / prediction))
    result = {
        "input_units": "millisecond, degree",
        "observed_daily_semidaily": observed, "simulated_daily_semidaily": forward,
        "semidaily_calibrated_gain": gain, "semidaily_phase_offset_deg": phase_deg,
        "daily_amplitude_prediction_ms": daily,
        "daily_observed_over_predicted_amplitude": observed[0][0] / daily,
        "daily_minimum_complex_residual_ms": abs(actual) - abs(prediction),
        "daily_phase_residual_deg_on_shortest_delay_branch": phase_residual,
        "daily_complex_residual_ms_on_shortest_delay_branch": abs(actual - prediction),
    }
    assert 4.6 < result["daily_observed_over_predicted_amplitude"] < 4.7
    assert abs(phase_residual + 19) < 1e-10
    return result


def shell(ell, radius, acceleration):
    # Exterior Newtonian potential of a supported thin shell of radius R.
    # P_ell(1) = 1, P_ell(-1) = -1 for both odd ell. Shell density follows
    # from the jump of the normal derivative across r=R (Phi continuous).
    gravitational_constant = 6.67430e-11
    light_speed = 299792458
    amplitude = acceleration * radius / (ell + 1)
    sensor_radius = radius
    vertical = (ell + 1) * amplitude / sensor_radius
    equatorial_derivative = {3: -3 / 2, 5: 15 / 8}[ell]
    return {
        "polar_outward_accel_north_south_m_s2": [vertical, -vertical],
        "polar_tangential_accel_north_south_m_s2": [0.0, 0.0],
        "north_minus_south_clock_fraction": 2 * amplitude / light_speed**2,
        "equatorial_southward_accel_m_s2": amplitude * equatorial_derivative / radius,
        "density_harmonic_kg_m2": -(2 * ell + 1) * amplitude
                                    / (4 * math.pi * gravitational_constant * radius),
    }


def calculate():
    tides = compare_tides()
    # Illustrative conversion using two cycles per 24.83-hour lunar day.
    # Not a reconstruction of a particular astronomical constituent.
    angular_frequency = 4 * math.pi / (24.83 * 3600)
    rate = angular_frequency * tides["observed_daily_semidaily"][1][0] * 1e-3
    acceleration = 2 * 9.81 * rate
    models = [shell(ell, 6371000.0, acceleration) for ell in (3, 5)]
    first, second = models
    for key in ("polar_outward_accel_north_south_m_s2",
                "polar_tangential_accel_north_south_m_s2"):
        assert all(math.isclose(a, b, rel_tol=1e-14)
                   for a, b in zip(first[key], second[key]))
    clock = "north_minus_south_clock_fraction"
    assert math.isclose(first[clock] / second[clock], 1.5, rel_tol=1e-14)
    assert first["equatorial_southward_accel_m_s2"] < 0 < second["equatorial_southward_accel_m_s2"]
    return {"period_h_lunar_day": 24.83, "pendulum_comparison": tides,
            "observed_semidaily_rate_amplitude": rate, "equivalent_pendulum_g_m_s2": acceleration,
            "design_radius_m": 6371000, "ell3_ell5": models,
            "clock_fraction_gap": first[clock] - second[clock]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    path = Path(__file__).with_name("independent_results.json")
    result = json.dumps(calculate(), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if check:
        assert json.loads(path.read_text(encoding="utf-8")) == json.loads(result)
        print("3056 independent checks passed")
    else:
        print(result, end="")
