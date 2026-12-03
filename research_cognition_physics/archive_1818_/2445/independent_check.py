"""Two conservative coupled membranes with one common mechanical readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def compute():
    fast_fraction = 1 / 16
    slow_fraction = 1 - fast_fraction
    slow_c2 = np.array([0.8, 1.0])
    fast_c2 = np.array([4.0, 1.0])
    total_tension = slow_fraction * slow_c2 + fast_fraction * fast_c2
    omega = 10.0
    spring = slow_fraction * fast_fraction * omega**2
    common = np.sqrt([slow_fraction, fast_fraction])
    spring_matrix = np.array([[spring / slow_fraction, -spring / np.prod(common)],
                              [-spring / np.prod(common), spring / fast_fraction]])
    assert np.allclose(total_tension, [1, 1])
    assert np.allclose(spring_matrix @ common, 0)
    kmax = 1.0
    b2 = slow_fraction * fast_fraction * (fast_c2[0] - slow_c2[0]) ** 2
    delta = b2 * kmax**2 / omega**2
    relative_error_bound = delta / (1 + math.sqrt(1 - delta))
    weight_bound = b2 * kmax**4 / omega**4
    samples = {}
    largest_errors = np.zeros(2)
    for angle in np.linspace(0, math.pi / 2, 91):
        direction2 = np.array([math.cos(angle)**2, math.sin(angle)**2])
        speeds = [slow_c2 @ direction2, fast_c2 @ direction2]
        for k in np.linspace(0.025, kmax, 40):
            dynamical = spring_matrix + np.diag(np.array(speeds) * k**2)
            eigenvalues, eigenvectors = np.linalg.eigh(dynamical)
            low_error = 1 - math.sqrt(eigenvalues[0]) / k
            optical_residue = (common @ eigenvectors[:, 1])**2
            largest_errors = np.maximum(largest_errors, [low_error, optical_residue])
            if k == kmax and (angle == 0 or angle == math.pi / 2):
                samples["x" if angle == 0 else "y"] = [
                    round(low_error, 10), round(float(optical_residue), 10)]
    assert largest_errors[0] <= relative_error_bound
    assert largest_errors[1] <= weight_bound
    sensor_time = 0.09
    station_distance = 0.12
    total_radius = 0.004
    pulse_duration = 0.004
    mass_fast = math.sqrt(spring / fast_fraction)
    positivity_window = math.pi / (2 * mass_fast)
    x_latest_first = station_distance / math.sqrt(fast_c2[0]) + total_radius + pulse_duration
    y_earliest = station_distance - total_radius
    assert x_latest_first < sensor_time < y_earliest < positivity_window
    fast_kernel_bound = (fast_fraction * math.cos(mass_fast * sensor_time)
                         / (2 * math.pi * math.sqrt(np.prod(fast_c2)) * sensor_time))
    assert fast_kernel_bound > 0
    return {
        "round": 2445, "density": [slow_fraction, fast_fraction], "tension_per_density_by_axis":
        {"slow": slow_c2.tolist(), "fast": fast_c2.tolist()}, "sum_tension": total_tension.tolist(),
        "mass_normalized_optical_gap": omega, "areal_spring": spring,
        "speed_unit_acoustic_low": 1.0, "test_band_k_max": kmax,
        "certified_bounds_all_angles": {"relative_acoustic_frequency_error": round(relative_error_bound, 10),
                                        "optical_spectral_weight": round(weight_bound, 10)},
        "kmax_results_relative_frequency_error_and_optical_weight": samples,
        "actual_front_radius_over_t_by_axis": [2.0, 1.0], "early_area_over_pi_t2": 2.0,
        "finite_aperture_test": {"sensor_distance": station_distance, "sum_source_detector_radii": total_radius,
                                 "pulse_duration": pulse_duration, "read_time": sensor_time,
                                 "x_upper_bound_first_arrival_all_source_detector_pairs_and_emission_times":
                                 round(x_latest_first, 8), "y_earliest": y_earliest,
                                 "positive_kernel_window_end": round(positivity_window, 10),
                                 "x_read_lower_per_unit_positive_drive": round(float(fast_kernel_bound), 10),
                                 "y_read": 0.0, "absolute_noise_per_read_for_strict_separation_less_than":
                                 round(float(fast_kernel_bound) / 2, 10)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = (json.dumps(compute(), indent=2, allow_nan=False) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if check or path.exists():
        assert result == path.read_bytes()
    else:
        with path.open("xb") as stream:
            stream.write(result)
    print("2445 independent", hashlib.sha256(result).hexdigest()[:12])
