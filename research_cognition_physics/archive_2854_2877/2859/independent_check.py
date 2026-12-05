"""Independent determinant, finite material-volume and finite-window tests for round 2859."""

import argparse
import json
import math
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(relative):
    return json.loads((HERE / relative).read_text(encoding="utf8"))


def high_precision_remainder(length, tidal_bound):
    # Evaluate the quartic remainder without subtracting O(z^2) in double precision.
    with localcontext() as ctx:
        ctx.prec = 66
        z2 = Decimal(str(length)) ** 2 * Decimal(str(tidal_bound))
        term = cosine = Decimal(1)
        for k in range(1, 26):
            term *= -z2 / ((2 * k - 1) * (2 * k))
            cosine += term
        return float(3 * (-cosine.ln() - z2 / 2))


def propagate_piecewise(pieces):
    """Exact matrix propagation on each constant symmetric tidal segment."""
    position = np.eye(3)
    velocity = np.zeros((3, 3))
    total_time = sum(dt for dt, _ in pieces)
    elapsed = 0.
    integral = 0.
    for dt, tidal in pieces:
        eigenvalues, frame = np.linalg.eigh(tidal)
        cosine, sinc = [], []
        for lam in eigenvalues:
            root = math.sqrt(abs(lam))
            if root == 0.:
                c, s = 1., dt
            elif lam > 0.:
                c, s = math.cos(root * dt), math.sin(root * dt) / root
            else:
                c, s = math.cosh(root * dt), math.sinh(root * dt) / root
            cosine.append(c)
            sinc.append(s)
        c = (frame * cosine) @ frame.T
        s = (frame * sinc) @ frame.T
        position, velocity = c @ position + s @ velocity, -tidal @ s @ position + c @ velocity
        integral += dt * (total_time - elapsed - dt / 2) * float(np.trace(tidal))
        elapsed += dt
    sign, log_volume = np.linalg.slogdet(position)
    assert sign > 0.
    norm = max(np.linalg.norm(tidal, 2) for _, tidal in pieces)
    remainder = high_precision_remainder(total_time, norm)
    spent = -log_volume - integral
    assert -1e-14 < spent <= remainder + 1e-14
    least = np.linalg.svd(position, compute_uv=False)[-1]
    assert least >= math.cos(total_time * math.sqrt(norm)) - 1e-14
    return float(log_volume), float(spent), float(least)


def vacuum_volume(z, steps):
    # z = tau sqrt(2m/r0^3), starting at rest on the time-symmetric slice.
    # r'' = -1/(2r^2); radial separation obeys l'' = l/r^3 in these units.
    def derivative(y):
        radius, speed, separation, rate = y[:4]
        return np.array([speed, -0.5 / radius**2, rate, separation / radius**3,
                         radius**2 * separation])

    h = z / steps
    y = np.array([1., 0., 1., 0., 0.])
    for _ in range(steps):
        k1 = derivative(y)
        k2 = derivative(y + h * k1 / 2)
        k3 = derivative(y + h * k2 / 2)
        k4 = derivative(y + h * k3)
        y += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return np.array([y[0]**2 * y[2], y[4] / z])


def analytic_and_material_tests():
    duration = 0.7
    first = np.diag([1., -1., 0.])
    flat, _, _ = propagate_piecewise([(duration, np.zeros((3, 3)))])
    same_trace, _, _ = propagate_piecewise([(duration, first)])
    exact = math.log(math.cos(duration) * math.cosh(duration))
    assert flat == 0 and abs(same_trace - exact) < 2e-15 and same_trace < 0
    c, s = math.cos(0.61), math.sin(0.61)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    second = rotation @ np.diag([-0.7, 0.9, 0.1]) @ rotation.T
    assert np.linalg.norm(first @ second - second @ first) > 0.5
    rotations = [(0.23, first), (0.47, second)]
    forward, focusing, least = propagate_piecewise(rotations)
    backward, _, _ = propagate_piecewise(list(reversed(rotations)))

    # Distinct positive cell measures on signal and reference rooms. Average volumes,
    # then form the odds, as required for the finite detector reading.
    initial_signal = np.array([0.6, 0.42])
    initial_reference = np.array([0.3, 0.66])
    signal = np.dot(initial_signal, np.exp([forward, backward]))
    reference = np.dot(initial_reference, np.exp([same_trace, flat]))
    p0 = initial_signal.sum() / (initial_signal.sum() + initial_reference.sum())
    p = signal / (signal + reference)
    max_trace = max(abs(np.trace(e)) for _, e in rotations)
    weighted_trace_cap = max_trace * duration**2 / 2
    estimate = (2 * weighted_trace_cap + high_precision_remainder(duration, 1)) / 4
    assert 0 < abs(p - p0) < estimate
    vacuum_differences = []
    for steps in (64, 128):
        near = vacuum_volume(0.03, steps)
        far = vacuum_volume(0.03 / 100**1.5, steps)
        vacuum_differences.append(0.5 - near / (near + far))
    assert max(abs(vacuum_differences[0] - vacuum_differences[1])) < 2e-15
    endpoint, averaged = vacuum_differences[-1]
    assert 2.53e-8 < endpoint < 2.54e-8
    assert 4.964e-9 < averaged < 5.163e-9
    return {
        "Schwarzschild_near_far_probability_difference": float(endpoint),
        "Schwarzschild_uniform_exposure_probability_difference": float(averaged),
        "equal_Ricci_trace_pair_log_volume_difference": exact,
        "rotating_tides_raychaudhuri_quadratic_integral": focusing,
        "rotating_tides_least_terminal_singular_value": least,
        "signal_reference_cell_probability_change": float(p - p0),
        "cell_probability_change_bound": float(estimate),
    }


def run():
    old_wall = read("../../archive_2824_2842/2840/inputs.json")
    detector = read("../../archive_2843_2853/2845/inputs.json")
    beam = read("../2854/inputs.json")
    initial = read("../2858/results.json")
    core_radius = beam["hbar_c_eVm"] / old_wall["wall_inverse_length_eV"]
    length = detector["max_polar_exposure_over_Rc"] * core_radius
    tidal_bound, ricci_bound = 1e-4, 1e-9  # SI m^-2, registered trial certificate
    z = length * math.sqrt(tidal_bound)
    remainder = high_precision_remainder(length, tidal_bound)
    integral = ricci_bound * length**2 / 2
    max_p_shift = (2 * integral + remainder) / 4
    initial_error = initial["event_probability_shift_fixed_marked_material_regions"]
    combined = max_p_shift + initial_error
    buffer = length / math.cos(z)
    assert combined < detector["calibration_error_p"]
    assert buffer < initial["shell_separation_areal_m_lower"] / 100000
    assert z**4 / 4 <= remainder <= z**4 / (4 * math.cos(z) ** 2)
    return {
        "numerical_task": {
            "proper_length_m": length,
            "weighted_Ricci_cap": integral,
            "positive_focusing_cap": remainder,
            "positive_focusing_bound_via_elementary_inequality": z**4 / (4 * math.cos(z) ** 2),
            "probability_error_including_initial": combined,
            "remaining_head_calibration_allocation": detector["calibration_error_p"] - combined,
            "initial_causal_buffer_m": buffer,
        },
        "independent_matrix_and_cell_tests": analytic_and_material_tests(),
    }


def close(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(close(left[k], right[k]) for k in left)
    return math.isclose(left, right, rel_tol=2e-12, abs_tol=5e-24)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    computed = run()
    target = HERE / "independent_results.json"
    if args.write:
        with target.open("x", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(computed, indent=2, allow_nan=False) + "\n")
    else:
        assert close(computed, read("independent_results.json"))
    print("2859 independent material-room and finite tidal-window checks passed")
