"""Independent finite-dimensional four-leg and five-rate check for round 2759."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def norm(x):
    return np.linalg.norm(x, "fro")


def random_matrix(rng, shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def make_legs(p, mass_a, mass_b, direction):
    def particle(mass, vector):
        return np.r_[np.hypot(p, mass), vector]
    vec = np.array([p, 0.0, 0.0])
    return [
        particle(mass_a, vec), particle(mass_b, -vec),
        particle(mass_a, p * direction), particle(mass_b, -p * direction),
    ]


def four_leg_amplitude(z, legs, hard, charge_a, charge_b):
    k = np.array([1, 0, 0, 1])
    pol = np.array([0, 1, 1j, 0]) / np.sqrt(2)
    eta = np.diag([1, -1, -1, -1])
    values = [(leg @ eta @ (pol + z * k))**2 / (leg @ eta @ k) for leg in legs]
    return (values[2] * charge_a + values[3] * charge_b) @ hard - hard @ (
        values[0] * charge_a + values[1] * charge_b)


def run():
    rng = np.random.default_rng(2759)
    errors = []
    robust_slacks = []
    spreads = []
    p = 0.75
    zmenu = np.array([-2., -1., 0., 1., 2.])
    n_a, n_b = 2, 3
    n = n_a * n_b
    legs = make_legs(p, 1.25, 2.5, np.array([0., 1., 0.]))
    for _ in range(12):
        a = random_matrix(rng, (n_a, n_a))
        b = random_matrix(rng, (n_b, n_b))
        a, b = (a + a.conj().T) / 2, (b + b.conj().T) / 2
        ca, cb = np.kron(a, np.eye(n_b)), np.kron(np.eye(n_a), b)
        d = ca - cb
        u = random_matrix(rng, (n, n)) + 3 * np.eye(n)
        u /= np.linalg.norm(u, 2)
        amps = [four_leg_amplitude(z, legs, u, ca, cb) for z in zmenu]
        rates = np.array([norm(op)**2 / n for op in amps])
        f, h = (amps[3] - amps[1]) / 2, (amps[1]+amps[3])/2 - amps[2]
        smin = np.linalg.svd(u, compute_uv=False)[-1]
        theory = np.sqrt(2)*p*(u @ d - 1j * d @ u)
        errors += [norm(f - theory), abs(norm(f)**2 -
                   2*p**2*(norm(u @ d)**2 + norm(d @ u)**2))]
        coeff = np.polynomial.polynomial.polyfit(zmenu, rates, 4)
        errors += [abs(coeff[4] - norm(h)**2 / n),
                   abs(coeff[2] - (norm(f)**2+2*np.vdot(amps[2], h).real)/n)]
        mean_a, mean_b = a.trace().real/n_a, b.trace().real/n_b
        variances = (norm(a-mean_a*np.eye(n_a))**2/n_a +
                     norm(b-mean_b*np.eye(n_b))**2/n_b + (mean_a-mean_b)**2)
        errors += [abs(norm(d)**2/n - variances)]
        robust_slacks += [norm(f)**2 - 4*p**2*smin**2*norm(d)**2]
        spreads += [max(rates) - min(rates)]
    assert max(errors) < 1e-10
    assert min(robust_slacks) > -1e-11 and min(spreads) > 0.01

    g = np.array([[2, 1j], [-1j, 1]])
    ca, cb = np.kron(g, np.eye(2)), np.kron(np.eye(2), g)
    swap = np.eye(4)[[0, 2, 1, 3]]
    def scan(direction, u, ga, gb):
        momentum = make_legs(p, 2., 2., np.array(direction, float))
        return [norm(four_leg_amplitude(z, momentum, u, ga, gb))**2/4 for z in zmenu]
    blind = scan([-1, 0, 0], swap, ca, cb)
    visible = scan([0, 1, 0], swap, ca, cb)
    u = np.diag([1, 0, 0, 0])
    diag_g = np.diag([1.,3.])
    partial = scan([0, 1, 0], u, np.kron(diag_g, np.eye(2)), np.kron(np.eye(2), diag_g))
    scalar = scan([0, 1, 0], swap, 2*np.eye(4), 2*np.eye(4))
    assert max(blind) < 1e-20 and np.ptp(visible) > .1
    assert np.ptp(partial) < 1e-12 and np.ptp(scalar) < 1e-12
    return {"round": 2759, "independent_complex_trials": len(spreads),
            "max_algebra_error_below": 1e-10,
            "minimum_full_block_rate_spread": round(float(min(spreads)), 9),
            "minimum_full_block_singular_bound_slack": round(float(min(robust_slacks)), 9),
            "equal_mass_swap_back_rates": np.round(blind, 9).tolist(),
            "equal_mass_swap_right_angle_rates": np.round(visible, 9).tolist(),
            "one_dimensional_visible_block_rates": np.round(partial, 9).tolist(),
            "constant_charge_right_angle_rates": np.round(scalar, 9).tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(), indent=2, ensure_ascii=False) + "\n").encode("utf8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert data == path.read_bytes()
    else:
        path.write_bytes(data)
    print("2759 independent", hashlib.sha256(data).hexdigest()[:12])
