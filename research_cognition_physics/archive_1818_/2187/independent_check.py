"""Test a two-fermion material response using only decomposable calibration states."""
import argparse
import itertools
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PAIRS = tuple(itertools.combinations(range(4), 2))


def exterior(scatter):
    return np.array([[np.linalg.det(scatter[np.ix_(outgoing, incoming)])
                      for incoming in PAIRS] for outgoing in PAIRS])


def wedge(u, v):
    return np.array([u[i]*v[j]-u[j]*v[i] for i,j in PAIRS])


def error_bound(basis_error, extra_error):
    def distance(e):
        return sqrt(2*e/(1+sqrt(1-e)))
    return min(1, sqrt(6)*distance(basis_error)
               + sqrt(8)*(distance(extra_error)+sqrt(6)*distance(basis_error)))


def run():
    # Basis is 0,1,2,s. The last address is a physical reference mode of the same species.
    u = np.array([1/sqrt(2), 0.5, 0, -0.5])
    v = np.array([0, 0.5, 1/sqrt(2), 0.5])
    assert np.allclose(np.array([u,v]) @ np.array([u,v]).T, np.eye(2))
    hold = wedge(u, v)
    weights = np.abs(hold)**2
    assert np.allclose(weights, np.array([1,2,1,1,2,1])/8)
    collision = np.diag([(-1 if 3 not in pair else 1) for pair in PAIRS])
    omega = np.exp(2j*np.pi/3)
    active = np.array([[omega**(i*j) for j in range(3)] for i in range(3)])/sqrt(3)
    scatter = np.eye(4, dtype=complex)
    scatter[:3,:3] = active
    scatter[3,3] = np.exp(0.27j)
    target = exterior(scatter)
    assert np.allclose(target.conj().T @ target, np.eye(6))
    assert np.allclose(target @ hold, wedge(scatter@u, scatter@v))
    assert np.allclose(exterior(np.exp(.41j)*scatter), np.exp(.82j)*target)
    rival = target @ collision
    basis_return = np.abs(np.diag(target.conj().T @ rival))**2
    signed_overlap = np.vdot(target @ hold, rival @ hold)
    assert np.allclose(basis_return, np.ones(6)) and abs(signed_overlap) < 1e-12
    for angle in [0, .2, 1.4, 2.8, np.pi]:
        dynamical = np.diag([np.exp(1j*angle) if 3 not in p else 1 for p in PAIRS])
        overlap = np.vdot(target@hold, target@dynamical@hold)
        assert np.isclose(abs(overlap)**2, np.cos(angle/2)**2)
    return {"six_setup_fidelities_with_hidden_pair_phase": [1]*6,
            "holdout_weights": weights.round(6).tolist(),
            "holdout_pass_at_zero_and_pi_pair_phase": [1,0],
            "entire_device_half_diamond_bound_at_one_part_per_million_each":
                round(error_bound(1e-6, 1e-6), 10),
            "carrier_count_each_trial": 2, "address_count": 4}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = run()
    if args.check:
        assert result == json.loads((HERE/"independent_results.json").read_bytes())
        print("Six two-fermion basis states plus a realizable Slater witness certify the common exterior action")
    else:
        print(json.dumps(result, indent=2))
