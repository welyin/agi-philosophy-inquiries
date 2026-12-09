"""Recoil-resolved test of a clamped four-spin oscillation in a finite window."""
import argparse
import json
from math import exp, factorial, pi
from pathlib import Path

import numpy as np


def evolve(circulating_fraction, charge_energy, limit, time):
    momentum = np.arange(-limit, limit + 1)
    size = len(momentum)
    shift = np.diag(np.ones(size - 1), 1)
    update = ((1.0 - circulating_fraction) * np.eye(size)
              + circulating_fraction * (shift + shift.T) / 2)
    kinetic = charge_energy * np.diag(momentum ** 2)
    # The two eigenvalues of the matter flip give separate scalar rotor evolutions.
    endpoints = []
    for sign in (1, -1):
        energy, basis = np.linalg.eigh(kinetic + sign * update)
        endpoints.append(basis @ (np.exp(-1j * time * energy) * basis[limit]))
    unchanged = np.abs((endpoints[0] + endpoints[1]) / 2) ** 2
    flipped = np.abs((endpoints[0] - endpoints[1]) / 2) ** 2
    assert abs(np.sum(unchanged + flipped) - 1) < 2e-12
    assert np.max(np.abs(flipped - flipped[::-1])) < 2e-12
    odd = momentum % 2 != 0
    return np.array([np.sum(flipped), np.sum(flipped[odd]), np.sum(unchanged[odd]),
                     np.sum((flipped + unchanged) * momentum ** 2)])


def calculate():
    time = pi / 2  # in units of hbar/g; clamped first complete transfer
    angle = 2*pi*(np.arange(2048) + 0.5) / 2048
    analytic_free = np.mean(np.sin(time*np.cos(angle))**2)
    rows = []
    for r in (0.0, 0.5, 1.0):
        for kinetic in (0.0, 0.5):
            result = evolve(r, kinetic, 18, time)
            ref = evolve(r, kinetic, 23, time)
            assert np.allclose(result, ref, atol=1e-11, rtol=0)
            if r == 1:
                assert abs(result[0] - result[1]) < 1e-12 and result[2] < 1e-12
                if kinetic == 0:
                    assert abs(result[0] - analytic_free) < 1e-12
                    assert abs(result[3] - time**2 / 2) < 1e-12
            if r == 0:
                assert abs(result[0] - 1) < 1e-12 and abs(result[3]) < 1e-12
            rows.append({"circulating_fraction": r, "E_C_over_g": kinetic,
                         "P_flip": round(result[0], 10),
                         "P_flip_and_odd": round(result[1], 10),
                         "P_unchanged_and_odd": round(result[2], 10),
                         "mean_squared_rotor_step": round(result[3], 10)})
    probability_tail_bound = 4 * exp(time) * time ** 19 / factorial(19)
    return {"rows": rows, "norm_based_bound_on_probability_cutoff_18": probability_tail_bound,
            "windows_ms_for_21_6Hz_and_2_9Hz": [round(500/f, 6) for f in (21.6, 2.9)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        expected = json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
        assert result == expected
    else:
        print(json.dumps(result, indent=2))
