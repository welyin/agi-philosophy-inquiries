"""Directional collision invariants on the null cone: finite rank and moving-parent tests."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def boost(p, velocity):
    velocity = np.asarray(velocity)
    beta2 = velocity @ velocity
    gam = 1 / math.sqrt(1 - beta2)
    dot = p[:, 1:] @ velocity
    original_e = p[:, 0]
    new_space = p[:, 1:] + ((gam**2 / (gam + 1)) * dot + gam * original_e)[:, None] * velocity
    return np.column_stack((gam * (original_e + dot), new_space))


def event(rng, n):
    units = rng.normal(size=(n, 3))
    units /= np.linalg.norm(units, axis=1)[:, None]
    energy = rng.gamma(shape=2, scale=1, size=n)
    initial = np.column_stack((energy, energy[:, None] * units))
    whole = initial.sum(axis=0)
    rest = boost(initial, -whole[1:] / whole[0])
    return rest / rest[:, 0].sum()


def features(p):
    e = p[:, 0]
    x, y, z = p[:, 1:].T
    return np.vstack((np.ones(len(e)), e, x, y, z, e**2, e*x, e*y, e*z,
                      (x*x-z*z)/e, (y*y-z*z)/e, x*y/e, x*z/e, y*z/e)).sum(axis=1)


def run(cfg):
    rng = np.random.default_rng(cfg["seed"])
    data = [event(rng, 4) for _ in range(cfg["number_four_body"])]
    two = event(rng, 2)
    parent = np.array(cfg["input_parent_four_momentum"])
    assert all(np.allclose(ev.sum(axis=0), parent) and
               np.allclose(np.linalg.norm(ev[:, 1:], axis=1), ev[:, 0]) for ev in [two] + data)
    four_rows = np.array([features(ev) for ev in data])
    joint = np.vstack((four_rows, features(two)))
    r_four = int(np.linalg.matrix_rank(four_rows, tol=1e-10))
    r_joint = int(np.linalg.matrix_rank(joint, tol=1e-10))
    assert (r_four, r_joint) == (10, 11)
    coeff = np.array(cfg["injected_calorimeter"])
    v = cfg["calibration_speed"]
    velocities = np.vstack((np.zeros(3), v*np.eye(3)))
    cal = np.array([boost(parent[None, :], b)[0] for b in velocities])
    readings = cal @ coeff
    recovered = np.linalg.solve(cal, readings)
    assert np.allclose(recovered, coeff)
    target = boost(parent[None, :], cfg["held_out_velocity"])[0]
    multipliers = np.linalg.solve(cal.T, target)
    # Use an explicitly interior tetrahedral configuration in the held-out experiment.
    # The post-boost energies also remain in the response interval proved for the rest parent.
    tetra = np.array([[1,1,1], [1,-1,-1], [-1,1,-1], [-1,-1,1]]) / math.sqrt(3)
    photons = np.column_stack((np.full(4, 0.25), tetra/4))
    moving = boost(photons, cfg["held_out_velocity"])
    assert np.max(moving[:, 0]) < 0.5
    assert np.isclose(moving.sum(axis=0) @ coeff, multipliers @ readings)
    return {"feature_count": joint.shape[1], "ranks_at_fixed_parent_four_then_both": [r_four, r_joint],
            "invisible_momentum_directions_after_both": joint.shape[1] - r_joint,
            "four_calorimetric_design_readings": list(map(float, readings)),
            "held_out_sum_of_photon_weights": float(moving.sum(axis=0) @ recovered),
            "held_out_photon_energies": list(map(float, moving[:, 0])),
            "held_out_absolute_uncertainty": float(np.sum(abs(multipliers)) * cfg["error_per_parent_readout"]),
            "positive_weight_minimum_per_energy_over_all_directions": float(coeff[0] - np.linalg.norm(coeff[1:]))}


def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
