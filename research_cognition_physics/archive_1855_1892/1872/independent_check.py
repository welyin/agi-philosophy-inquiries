"""Path-only orientation test on three material clocks. Times below use 1/omega."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TARGET = HERE / "independent_results.json"
J = np.array([[0., 1.], [-1., 0.]])
I = np.eye(2)


def product(items):
    result = np.array([[1.]])
    for item in items:
        result = np.kron(result, item)
    return result


def rotation(theta):
    return math.cos(theta) * I + math.sin(theta) * J


def state_of_path(freq, times, weights):
    difference = times[:, None] - times[None, :]
    return np.sqrt(np.outer(weights, weights)) * np.cos(freq * difference)


def check_equal(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=1e-12)


def calculate():
    generators = [product([J if pos == active else I for pos in range(3)])
                  for active in range(3)]
    a, b, c = generators
    identity = np.eye(8)
    same = (identity - a @ b) @ (identity - a @ c) / 4
    check_equal(same @ same, same)
    check_equal(np.trace(same), 2)

    times = np.arange(3) * math.pi / 3
    weights = np.full(3, 1 / 3)
    signs = np.array([1., -1., 1.])
    branches = [product([rotation(t)] * 3) for t in times]
    bright = sum(s * weight * gate for s, weight, gate in zip(signs, weights, branches))
    check_equal(bright, same)
    rho_good = state_of_path(3, times, weights)
    rho_bad = state_of_path(1, times, weights)
    check_equal(rho_good, np.outer(signs, signs) / 3)
    check_equal(rho_bad, (np.eye(3) - rho_good) / 2)

    # Exact recovery of all eight input columns when the copied flag is coherent.
    controlled = np.zeros((24, 24))
    for index, gate in enumerate(branches):
        controlled[index*8:(index+1)*8, index*8:(index+1)*8] = gate
    prepared = np.kron(np.sqrt(weights)[:, None], identity)
    for projector, sector in [(rho_good,same), (np.eye(3)-rho_good,identity-same)]:
        decoded = controlled.T @ np.kron(projector, identity) @ controlled @ prepared
        check_equal(decoded, prepared @ sector)

    # Nonuniform permitted delays, priors, and optimal path readout.
    times_test = np.array([0., .03, .11, .39, .84])
    weights_test = np.array([.14, .18, .27, .15, .26])
    test3 = state_of_path(3, times_test, weights_test)
    test1 = state_of_path(1, times_test, weights_test)
    m2, m4 = [weights_test @ np.exp(1j * k * times_test) for k in (2,4)]
    overlap = np.trace(test3 @ test1)
    check_equal(overlap, (abs(m2)**2 + abs(m4)**2) / 2)
    perr = .5 - .25 * abs(np.linalg.eigvalsh(test3-test1)).sum()
    lower = (1-math.sin(np.ptp(times_test))) / 2
    assert perr >= lower > 0

    # Errors below are independent specifications in dimensionless clock units.
    relative_gap_error, timing_error, per_mixer_error = .005, .002, .001
    term = 3 * relative_gap_error * times.mean() + 3 * (1+relative_gap_error)*timing_error
    amplitude_error = term + 2 * per_mixer_error
    for offsets in itertools.product((-relative_gap_error, relative_gap_error), repeat=3):
        for shifts in itertools.product((-timing_error, timing_error), repeat=2):
            imperfect_times = times + [0., *shifts]
            actual = sum(sign * w * product([rotation((1+e)*t) for e in offsets])
                         for sign, w, t in zip(signs, weights, imperfect_times))
            assert np.linalg.norm(actual - same, ord=2) <= term + 1e-12

    return {
        "units": "delay multiplied by independently calibrated omega",
        "minimum_span": round(2*math.pi/3, 10),
        "port_density_good_spectrum": [0, 0, 1],
        "port_density_bad_spectrum": [0, .5, .5],
        "material_sector_ranks": [2, 6],
        "entanglement_fidelity_after_permanent_binary_copy": .625,
        "nonuniform_example": {"overlap": round(overlap,10), "optimal_equal_prior_error":round(perr,10),
                               "speed_error_lower_bound":round(lower,10)},
        "relative_frequency_error":relative_gap_error, "timing_error_times_omega":timing_error,
        "mixer_operator_error":per_mixer_error,
        "bright_amplitude_error_bound":round(amplitude_error,10),
        "good_acceptance_floor":round((1-amplitude_error)**2,10),
        "bad_acceptance_ceiling":round(amplitude_error**2,10),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        if result != json.loads(TARGET.read_bytes()):
            raise SystemExit("1872 independent results disagree")
        print("1872 independent", hashlib.sha256(TARGET.read_bytes()).hexdigest()[:12])
    else:
        TARGET.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
