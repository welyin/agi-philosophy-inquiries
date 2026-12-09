"""Independent algebraic diagnostics of link capacity and a finite energy-source dilation."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def determinant_action(capacity):
    # Evaluate the epsilon-contracted determinant on right-filled states.
    # One constituent can change its endpoint at most once.
    states = list(itertools.product(range(3), repeat=capacity))
    index = {s: i for i, s in enumerate(states)}
    det = np.zeros((len(states), len(states)))
    perms = list(itertools.permutations(range(3)))

    def sign(p):
        return (-1)**sum(p[i] > p[j] for i in range(3) for j in range(i+1, 3))

    for order in itertools.permutations(range(capacity), 3):
        for row, col in itertools.product(perms, repeat=2):
            to = tuple(row[order.index(i)] for i in range(capacity))
            fr = tuple(col[order.index(i)] for i in range(capacity))
            det[index[to], index[fr]] += sign(row)*sign(col)/6
    singular = np.linalg.svd(det, compute_uv=False)
    rank = np.count_nonzero(singular > 1e-10)
    assert rank == (1 if capacity == 3 else 0)
    if capacity == 3:
        eps = np.array([sign(s) if len(set(s)) == 3 else 0 for s in states])/math.sqrt(6)
        np.testing.assert_allclose(det, 6*np.outer(eps, eps), atol=1e-13)
    return float(singular[0])


def energy_lift(cfg):
    levels, start = cfg["battery_levels"], cfg["battery_initial_level"]
    initial = np.zeros(4*levels, complex)
    initial[start] = 1
    joint = np.eye(4*levels, dtype=complex)
    total_energy = np.diag(np.arange(4).repeat(levels)+np.tile(np.arange(levels), 4))
    for j, theta_pi in enumerate(cfg["hops_in_pi"]):
        theta = math.pi*theta_pi
        gate = np.eye(4*levels, dtype=complex)
        for k in range(1, levels):
            ids = [j*levels+k, (j+1)*levels+k-1]
            gate[np.ix_(ids, ids)] = [[math.cos(theta), -1j*math.sin(theta)],
                                       [-1j*math.sin(theta), math.cos(theta)]]
        assert np.linalg.norm(total_energy@gate-gate@total_energy) < 1e-13
        joint = gate@joint
    flux = np.abs((joint@initial).reshape(4, levels))**2
    shell = [(j, k) for j, k in np.argwhere(flux > 1e-12)]
    assert all(j+k == start for j, k in shell)
    amounts = flux.sum(axis=1) @ np.arange(4)
    phase = np.diag(np.repeat([1, 1, 1, -1], levels))
    back = joint.conj().T @ phase @ joint @ initial
    assert abs(abs(back[start])**2-25/64)<1e-13
    return {"battery_mean_cost": float(cfg["flux_gap"]*amounts),
            "restored_input_and_battery_at_pi": float(abs(back[start])**2)}


def solve():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    return {"det_singular_value_per_capacity": [determinant_action(i) for i in (1, 2, 3)],
            "optional_conserving_dilation": energy_lift(cfg)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    args = p.parse_args()
    res = solve()
    target = HERE/"capacity_results.json"
    if args.write:
        with target.open("x", encoding="utf8") as f:
            f.write(json.dumps(res, indent=2)+"\n")
    else:
        saved = json.loads(target.read_bytes())
        np.testing.assert_allclose(res["det_singular_value_per_capacity"],
                                   saved["det_singular_value_per_capacity"], atol=1e-13)
        for k, value in res["optional_conserving_dilation"].items():
            np.testing.assert_allclose(value, saved["optional_conserving_dilation"][k], atol=1e-13)
        print("Link determinant capacity and finite 11-level energy-preserving comparison checked.")
