"""Independent tests of a recoiling clock, a sampled diamond cut and the missing area."""

import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import numpy as np


def round_data(value):
    if isinstance(value, dict):
        return {key: round_data(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [round_data(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 10) or 0.0
    return value


def recoil_protocol(fraction_before, duration, rapidity):
    # Integrate the two null components of the clock four-velocity independently.
    quadrature, weights = np.polynomial.legendre.leggauss(12)
    rapidities = rapidity * (quadrature + 1.0) / 2.0
    pre = fraction_before - duration / 2.0
    post = 1.0 - fraction_before - duration / 2.0
    if min(pre, post) < 0:
        raise ValueError("Pulse overlaps a tip")
    null_times = []
    for sign in (-1, 1):
        ramp = duration * np.dot(weights, np.exp(sign * rapidities)) / 2.0
        null_times.append(pre + ramp + post * math.exp(sign * rapidity))
    return null_times[0] * null_times[1]


def boost_events(events, speed):
    gamma = 1.0 / math.sqrt(1.0 - speed**2)
    result = events.copy()
    result[:, 0] = gamma * (events[:, 0] + speed * events[:, 1])
    result[:, 1] = gamma * (events[:, 1] + speed * events[:, 0])
    return result


def sampled_surface(events, include_timestamps):
    # Triangular spacelike faces between the six local relay events.
    metric = np.diag([-float(include_timestamps), 1.0, 1.0, 1.0])
    total = 0.0
    for sx, sy, sz in product((0, 1), repeat=3):
        a, b, c = events[[sx, 2 + sy, 4 + sz]]
        edges = np.stack((b - a, c - a))
        gram = edges @ metric @ edges.T
        total += math.sqrt(np.linalg.det(gram)) / 2.0
    return total


def conformal_check(strength):
    # Fixed rest-frame waist radius is one. The radial cutoff equals one here.
    u, weights = np.polynomial.legendre.leggauss(20)
    phi = 2.0 * math.pi * (np.arange(48) + 0.5) / 48
    sin_theta = np.sqrt(1.0 - u[:, None] ** 2)
    nx = sin_theta * np.cos(phi)
    ny = sin_theta * np.sin(phi)
    nz = u[:, None]
    shape = (nx * ny * nz) ** 2
    proper_area_ratio = np.sum(weights[:, None] * (1.0 - strength * shape)) / (2 * len(phi))

    angle = 0.05
    # Any direction in the test cap about (1,1,1)/sqrt(3) has each component >= lower.
    lower = math.cos(angle) / math.sqrt(3.0) - math.sqrt(2.0 / 3.0) * math.sin(angle)
    min_deficit_in_cap = strength * lower**6
    bound_axis_cap = strength * math.sin(angle)**4 / 4.0
    return {
        "integrated_area_ratio": proper_area_ratio,
        "exact_area_ratio": 1.0 - strength / 105.0,
        "six_axes_local_area_ratio": 1.0,
        "body_diagonal_local_area_ratio": 1.0 - strength / 27.0,
        "cap_half_angle_radians": angle,
        "guaranteed_relative_deficit_body_diagonal_cap": min_deficit_in_cap,
        "max_relative_deficit_axis_cap": bound_axis_cap,
    }


def compute():
    eta = math.log(1.5)
    width = 0.02
    kicks = {}
    error = (2 * width - width**2) * (math.cosh(eta) - 1.0)
    for fraction in (0.25, 0.5):
        abrupt = recoil_protocol(fraction, 0.0, eta)
        smooth = recoil_protocol(fraction, width, eta)
        assert abs(abrupt - (1.0 + 2*fraction*(1-fraction)*(math.cosh(eta)-1.0))) < 1e-12
        assert abs(smooth - abrupt) <= error
        assert 1 <= smooth <= math.cosh(eta / 2.0)**2 + 1e-12
        kicks[str(fraction)] = {"step_squared_interval": abrupt, "ramp_squared_interval": smooth}
    assert kicks["0.5"]["step_squared_interval"] - kicks["0.25"]["step_squared_interval"] > 2*error

    positive_and_negative_axes = np.repeat(np.eye(3), 2, axis=0)
    positive_and_negative_axes[1::2] *= -1.0
    events = np.column_stack((np.zeros(6), positive_and_negative_axes))
    boost = 0.6
    measured = boost_events(events, boost)
    corrected = sampled_surface(measured, True)
    spatial_only = sampled_surface(measured, False)
    assert abs(corrected - 4*math.sqrt(3.0)) < 1e-12
    assert spatial_only > 1.1 * corrected
    rival = conformal_check(21 / 5)
    assert abs(rival["integrated_area_ratio"] - rival["exact_area_ratio"]) < 1e-12
    assert rival["guaranteed_relative_deficit_body_diagonal_cap"] > 0.09
    return round_data({
        "round": 2647, "normalized_clock_duration": 1.0, "rapidity": eta,
        "pulse_duration_fraction": width, "pulse_squared_interval_error_bound": error,
        "collinear_diameter_upper": math.cosh(eta/2.0)**2, "kick_windows": kicks,
        "rest_waist_radius_for_surface_test": 1.0, "boost_speed": boost,
        "intrinsic_time_tagged_octahedron_area": corrected,
        "spatial_projection_octahedron_area": spatial_only,
        "spatial_only_relative_overestimate": spatial_only / corrected - 1,
        "smooth_conformal_competitor": rival,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = compute()
    out = Path(__file__).with_name("independent_results.json")
    if check:
        if json.loads(out.read_text(encoding="utf-8")) != result:
            raise ValueError("Saved independent result differs")
    else:
        out.write_bytes((json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    digest = hashlib.sha256(json.dumps(result, sort_keys=True).encode("utf-8")).hexdigest()
    print("2647 independent", digest[:12])


if __name__ == "__main__":
    main()
