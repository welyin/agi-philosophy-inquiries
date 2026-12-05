"""Autonomous rectangular cavity and passive shear support in mechanical time units."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
SPRING = INPUT["spring_over_photon_energy"]
OUTPUT = HERE / "results.json"


def photon(q, branch):
    return math.sqrt(math.cosh(2*q) + branch * 0.6 * math.sinh(2*q))


def potential(q, branch):
    return SPRING * q*q/2 + photon(q, branch)


def slope(q, branch):
    return SPRING*q + (math.sinh(2*q) + branch*0.6*math.cosh(2*q)) / photon(q, branch)


def bisect(f, left, right):
    orientation = 1 if f(left) < 0 else -1
    assert f(left) * f(right) <= 0
    for _ in range(62):
        mid = (left + right) / 2
        if orientation * f(mid) < 0:
            left = mid
        else:
            right = mid
    return (left + right) / 2


def orbit(start, order):
    minimum = bisect(lambda q: slope(q, 1), -0.5, 0)
    total = potential(start, 1)
    left = bisect(lambda q: potential(q, 1)-total, -1, minimum)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    angles = (nodes + 1)*math.pi/2
    half_range = (start - left)/2
    points = (start + left)/2 + half_range*np.cos(angles)
    integrand = [half_range*math.sin(t)/math.sqrt(total - potential(q, 1))
                 for q, t in zip(points, angles)]
    period = math.sqrt(2)*math.pi/2 * float(weights @ integrand)
    return left, period


def velocity_verlet(start, branch, duration, steps):
    q, momentum = start, 0.0
    acceleration = -slope(q, branch)
    dt = duration/steps
    total = potential(q, branch)
    largest_error = 0.0
    midpoint = None
    for i in range(steps):
        momentum += dt * acceleration/2
        q += dt * momentum
        acceleration = -slope(q, branch)
        momentum += dt * acceleration/2
        error = abs(momentum**2/2 + potential(q, branch) - total)
        largest_error = max(largest_error, error)
        if i + 1 == steps//2:
            midpoint = (q, momentum)
    return np.array([q, momentum]), np.array(midpoint), largest_error


def numbers(values):
    return np.round(np.asarray(values), 9).tolist()


def calculate():
    parent = HERE.parent
    source = json.loads((parent / "2645/inputs.json").read_text(encoding="utf-8"))
    assert source["initial_aspect"] == 1 and source["fixed_transverse_area"] == 1
    assert source["loading_photon_energy"] == 1
    turn, period = orbit(0, 64)
    assert abs(period - orbit(0, 40)[1]) < 1e-7
    qmin = bisect(lambda q: slope(q, 1), turn, 0)
    traces = [velocity_verlet(0, s, period, 8000) for s in (1, -1)]
    for end, mid, error in traces:
        assert np.linalg.norm(end) < 3e-7 and error < 3e-7
        assert abs(abs(mid[0]) + turn) < 3e-7
    assert np.linalg.norm(traces[0][1] + traces[1][1]) < 1e-11
    alt = INPUT["alternative_initial_q_and_scaled_p"][0]
    alt_turn, alt_period = orbit(alt, 64)
    alt_paths = [velocity_verlet(alt, s, period, 18000)[0] for s in (1, -1)]
    assert 0.99 < period/alt_period < 0.999
    assert np.linalg.norm(alt_paths[0] - [alt, 0]) > 0.01
    assert np.linalg.norm(alt_paths[0] - alt_paths[1]) > 0.015
    extent = INPUT["effective_window_abs_q"]
    assert max(abs(alt_turn), abs(turn), abs(alt)) < extent
    inertia = INPUT["inertia_over_single_ballast_mass_halfside_squared"]
    min_rotor_part = inertia - 4*math.cosh(2*extent)
    assert min_rotor_part > 0
    amax = max(abs(slope(q, 1)) for q in (turn, 0))
    timing_error = amax * INPUT["readout_halfwindow_over_mechanical_time"]**2 / 2
    quad_err = 8 * math.cosh(2*abs(turn)) * timing_error
    return {"round": 2653, "turn_q_plus": numbers(turn), "minimum_q_plus": numbers(qmin),
            "period_over_t_star": numbers(period),
            "turning_budget_in_Delta": {"photon": numbers(photon(turn, 1)),
                "spring": numbers(SPRING*turn**2/2), "kinetic": 0},
            "maximum_kinetic_in_Delta": numbers(1-potential(qmin, 1)),
            "turning_quadrupoles_in_m_ell_squared": numbers([s*4*math.sinh(2*turn) for s in (1,-1)]),
            "maximum_midwindow_q_error": numbers(timing_error),
            "maximum_midwindow_quadrupole_error": numbers(quad_err),
            "minimum_rotor_effective_inertia_in_window": numbers(min_rotor_part),
            "alternative_turn": numbers(alt_turn), "alternative_period_over_t_star": numbers(alt_period),
            "alternative_final_q_p_at_original_period": numbers(alt_paths),
            "maximum_verlet_energy_error_in_Delta": numbers(max(row[2] for row in traces))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    data = calculate()
    raw = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()
    if opt.check:
        assert json.loads(OUTPUT.read_text(encoding="utf-8")) == data
    else:
        OUTPUT.write_bytes(raw)
    print("2653 main", hashlib.sha256(raw).hexdigest()[:12])
