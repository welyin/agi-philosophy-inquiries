"""Sector-sensitive jump with exactly the reference lifetime on the prepared state."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def emission_map(hamiltonian, gamma):
    n = len(hamiltonian)
    origin = np.eye(n)[:, 0]
    orth = hamiltonian @ origin - hamiltonian[0, 0] * origin
    return math.sqrt(gamma)*np.eye(n) + 2j*np.outer(origin, orth.conj())/math.sqrt(gamma)


def calculate():
    h = 4/math.sqrt(3)
    omega = math.sqrt(7)
    first = np.array([[0, h, 0], [h, 0, math.sqrt(5/3)], [0, math.sqrt(5/3), 0]])
    origin = np.array([1., 0., 0.])
    length = math.pi/omega
    eigen, vectors = np.linalg.eigh(first)
    nodes, weights = np.polynomial.legendre.leggauss(120)
    t = (1+nodes)*length/2
    probability = np.array([abs((vectors @ (np.exp(-1j*eigen*x)*(vectors.T @ origin)))[1])**2 for x in t])
    assert np.allclose(probability, (16/21)*np.sin(omega*t)**2)
    rows = []
    for gamma in (.2, 1., 4.):
        uniform = (8/21)*(-math.expm1(-gamma*length))*28/(gamma*gamma+28)
        integral = length/2*float(weights @ (gamma*np.exp(-gamma*t)*probability))
        assert math.isclose(integral, uniform, abs_tol=2e-13)
        middle_gate = math.exp(-gamma*length/4) - math.exp(-3*gamma*length/4)
        jump = emission_map(first, gamma)
        k = jump.conj().T @ jump
        generator = -1j*first - k/2
        assert np.allclose(generator @ origin, -gamma*origin/2)
        assert np.allclose(jump @ origin, math.sqrt(gamma)*origin)
        assert np.min(np.linalg.eigvalsh(k)) > 0
        # This identity also holds as the contact and its assisted emission change together.
        for other in (np.diag([-.7, .2, 1.9]), first+.3*np.eye(3), first/2, np.zeros((3, 3))):
            lk = emission_map(other, gamma)
            gk = -1j*other-lk.conj().T @ lk/2
            assert np.allclose(gk @ origin, (-gamma/2-1j*other[0, 0])*origin)
        rows.append({"gamma_over_g": gamma, "reference_first_odd_all_starts": round(uniform, 10),
                     "same_timestamps_assisted_jump_odd_all_starts": 0.,
                     "reference_gate_fraction": round(middle_gate, 10),
                     "middle_gate_shape_only_odd_lower": round(8*middle_gate/21, 10),
                     "initial_decay_rate_of_odd_probe_over_g": round(float(k[1, 1].real), 10)})
    return {"round": 2358, "first_duration_times_g": round(length, 10), "examples": rows,
            "calcium_author_fitted_lifetime_over_natural": round(5.0/4.7, 10),
            "calcium_author_fitted_angular_amplitude_over_untrapped_expectation": round(.21/.37, 10),
            "calcium_fit_angular_larmor_omega_rad_per_s": 9e8}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    payload = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("2358 independent mismatch")
    else:
        with path.open("xb") as handle:
            handle.write(payload)
    print("2358 independent", hashlib.sha256(payload).hexdigest()[:12])
