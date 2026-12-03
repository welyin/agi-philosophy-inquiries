"""Finite-window mechanical response and C-even two-copy energy selection."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def window(n, width):
    return np.sinc(n * width / (2*math.pi)) * cmath.exp(.5j*n*width)


def mirrors():
    levels = 7
    annih = np.diag(np.sqrt(np.arange(1, levels)), 1)
    low = np.kron(annih, np.eye(levels))
    high = np.kron(np.eye(levels), annih)
    e, o = 2 * levels, 1
    def pressure(bias, width, time=None):
        parts = {-2: high, -1: low, 0: bias*np.eye(levels**2),
                 1: low.T, 2: high.T}
        # Ordinary matrix products implement the physical ordering of B squared.
        coeff = lambda n: (window(n, width) if time is None else cmath.exp(1j*n*time))
        return sum(a @ b * coeff(i+j) for i, a in parts.items()
                   for j, b in parts.items())
    values = {}
    for periods in (0., .25, .5, 1., 1.05, 5.5):
        width = 2*math.pi*periods
        positive, negative = (pressure(b, width) for b in (1., -1.))
        double_difference = (positive @ positive - negative @ negative)[e, o].real
        # The other half-frequency rail has no support on this particular mirror.
        double_difference /= 2*math.sqrt(2)
        prediction = 4 * (abs(window(2, width))**2 + 2*abs(window(1, width))**2)
        assert math.isclose(double_difference, prediction, abs_tol=1e-12)
        assert abs(positive[e, o]) + abs(negative[e, o]) < 1e-12
        values[str(periods)] = round(double_difference/12, 10)
    for tau in (.3, 1.1, 2.7):
        a, b = pressure(1., 0., 0.), pressure(1., 0., tau)
        assert abs((a @ b - b @ a)[e, o]) < 1e-12
    return values


def plus_only(phase1, phase2):
    def amplitudes(phi):
        return {(2, 0, 0): .5, (0, 2, 0): .5,
                (0, 0, 1): cmath.exp(1j*phi)/math.sqrt(2)}
    by_occupation = {}
    for u, alpha in amplitudes(phase1).items():
        for v, beta in amplitudes(phase2).items():
            output = tuple(i+j for i, j in zip(u, v))
            assert output[0]+output[1]+2*output[2] == 4
            factor = math.prod(math.sqrt(math.comb(k, i))
                               for k, i in zip(output, u)) / 2**(sum(output)/2)
            by_occupation[output] = by_occupation.get(output, 0.) + alpha * beta * factor
    prob = sum(abs(amplitude)**2 for amplitude in by_occupation.values())
    assert math.isclose(prob, .25+math.cos(phase1-phase2)/16, abs_tol=1e-12)
    return prob


def calculate():
    rates = {}
    for phase in (0., .5, 1.):
        p = plus_only(0., phase * math.pi)
        for shared in (.53, 2.91):
            assert math.isclose(plus_only(shared, shared+phase*math.pi), p, abs_tol=1e-12)
        rates[str(phase)] = round(p, 12)
    p0, p1 = rates["0.0"], rates["1.0"]
    return {
        "impulse_double_difference_over_short_window_by_optical_periods": mirrors(),
        "positive_output_receives_all_four_energy_units_by_relative_phase_in_pi": rates,
        "independent_random_phases_four_energy_units_probability": (p0+p1)/2,
        "worst_case_unlabelled_contamination_ceiling_for_disjoint_branches":
            round((p0-p1)/(1+p0-p1), 12),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    body = json.dumps(result, indent=2, sort_keys=True) + "\n"
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("Stored independent results differ")
    else:
        path.write_text(body, encoding="utf-8")
    print("1976 independent", hashlib.sha256(body.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
