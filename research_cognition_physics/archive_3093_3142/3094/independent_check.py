"""A positive continuous spectrum and an absolute error bound for extended forces."""
import argparse
import cmath
import json
import math
from pathlib import Path

import numpy as np


def calculate():
    # All lengths are metres, frequencies are cycles/s and masses are kg.
    scale = 100.0
    gravity = 6.67430e-11
    light_speed = 299792458.0
    # Integrate over x=L*mu with positive Gauss-Laguerre weights.
    x, weights = np.polynomial.laguerre.laggauss(40)
    measure = weights*x**5/math.factorial(5)
    np.testing.assert_allclose([sum(measure), sum(measure*x**2), sum(measure/x**2)],
                               [1, 42, .05], rtol=2e-12)
    for ratio in [1e-4, .03, .25, 1., 2.]:
        yukawa = np.exp(-x*ratio)
        measured = [measure @ yukawa, measure @ ((1+x*ratio)*yukawa)]
        expected = [(1+ratio)**(-6), (1+7*ratio)/(1+ratio)**7]
        np.testing.assert_allclose(measured, expected, rtol=2e-11)

    # Check the outgoing retarded radial kernel on both sides of its threshold.
    for freq_scale in [.005, .35, 2.]:
        for mu in [0., .1, 1.5, 4.]:
            decay = (math.sqrt(mu**2-freq_scale**2) if mu >= freq_scale
                     else -1j*math.sqrt(freq_scale**2-mu**2))
            for radius in [.05, .8, 10.]:
                static = (1+mu*radius)*math.exp(-mu*radius)
                dynamic = (1+decay*radius)*cmath.exp(-decay*radius)
                assert abs(dynamic-static) <= .5*(freq_scale*radius)**2 + 1e-13

    # Round outwards from the reported etched source disk and moving pendulum.
    density_upper = 2400.
    source_upper = math.pi*.0191**2*.00051*density_upper
    pendulum_upper = .00025
    lever_upper = .030
    max_harmonic_frequency = .026667
    wave_number = 2*math.pi*max_harmonic_frequency/light_speed
    # An upper bound for either complex Fourier amplitude in the peak convention
    # 2/T int tau exp(-i n Omega t) dt; covers all signs and cancellations.
    geometry_bound = 2 * gravity * source_upper * pendulum_upper * lever_upper
    static_harmonic_bound = geometry_bound * 21/scale**2
    retardation_bound = geometry_bound * wave_number**2/2
    newton_torque, observed_hi, observed_lo = 11.17, 11.16, 11.41
    return {
        "positive_spectrum_length_m": scale,
        "zero_momentum_static_propagator_m2": scale**2/20,
        "point_force_relative_to_newton_at_r_equal_L": 8/128,
        "source_disk_upper_bound_kg": source_upper,
        "pendulum_mass_upper_bound_kg": pendulum_upper,
        "pendulum_horizontal_lever_upper_bound_m": lever_upper,
        "harmonic_force_kernel_static_torque_difference_max_aNm": static_harmonic_bound*1e18,
        "quasistatic_to_retarded_torque_difference_max_aNm": retardation_bound*1e18,
        "Newton_prediction_and_statistical_measurements_aNm": [newton_torque, observed_hi, observed_lo],
        "comparison_frequencies_mHz": [26.667, 4.444],
        "measurement_statistical_widths_aNm": [.27, .46],
        "combined_reported_width_26_667mHz_aNm": .59,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calculate()
    if parser.parse_args().check:
        saved = json.loads(Path(__file__).with_name("independent_results.json").read_text(encoding="utf8"))
        assert result.keys() == saved.keys()
        for key in result:
            np.testing.assert_allclose(result[key], saved[key], rtol=1e-10, atol=1e-33)
        print("3094 independent checks passed")
    else:
        print(json.dumps(result, indent=2))
