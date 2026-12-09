"""Autonomous update with one physical bias on the last rate reference."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def model(wall, bias):
    flux = np.diag([0., 1.2])
    exchange = .2 * np.array([[1., math.sqrt(8)], [math.sqrt(8), -1.]])
    matter = flux + exchange
    h = np.zeros((10, 10))
    for k in range(5):
        rates = (.5 if k == 0 else 1., 1. if k == 4 else .5)
        block = rates[0] * flux + rates[1] * exchange
        offset = bias if k == 4 else (wall if 0 < k < 4 else 0.)
        h[2*k:2*k+2, 2*k:2*k+2] = block + offset * np.eye(2)
        if k:
            h[2*k-2:2*k, 2*k:2*k+2] = .4 * np.eye(2)
            h[2*k:2*k+2, 2*k-2:2*k] = .4 * np.eye(2)
    return h, np.linalg.eigh(matter)


def solve(wall, bias, hold):
    h, (matter_e, states) = model(wall, bias)
    e, v = np.linalg.eigh(h)
    assert min(np.diff(e)) > 1.e-9
    lines = []
    for j, energy in enumerate(matter_e):
        start = np.zeros(10)
        target = np.zeros(10)
        start[:2], target[-2:] = states[:, j], states[:, j]
        av = [x @ h @ x for x in (start, target)]
        var = [np.linalg.norm(h @ x - mean * x)**2
               for x, mean in zip((start, target), av)]
        assert np.allclose(var, [.16, .16])
        delta = av[1]-av[0]
        assert abs(delta - (bias+energy/2)) < 3.e-14
        joint = (target @ v) * (v.T @ start)
        ub_from_spectrum = np.sum(np.abs(joint))**2
        ub_from_moments = .64/(.64+delta**2)
        evolved = v @ (np.exp(-1j * e * hold) * (v.T @ start))
        p_joint = abs(target @ evolved)**2
        assert p_joint <= ub_from_spectrum + 2.e-13
        assert ub_from_spectrum <= ub_from_moments + 2.e-13
        lines.append({"bare_matter_energy": float(energy),
                      "target_minus_input_mean_energy": float(delta),
                      "full_endpoint_variances": [float(val) for val in var],
                      "all_time_bound_two_moments": float(ub_from_moments),
                      "all_time_bound_full_spectrum": float(ub_from_spectrum),
                      "success_at_empty_update_time": float(p_joint),
                      "right_arrival_including_wrong_matter": float(np.linalg.norm(evolved[-2:])**2),
                      "matter_change_given_right_joint_probability":
                          float(abs(states[:, 1-j] @ evolved[-2:])**2)})
    return lines


def run():
    g = .4
    _, (energies, _) = model(4., 0.)
    gap = energies[1]-energies[0]
    biases = {"match_lower_bare_line": -energies[0]/2,
              "minimax_bare_detuning": -np.mean(energies)/2,
              "match_upper_bare_line": -energies[1]/2}
    rows = []
    for wall in (2., 4., 6.):
        empty = np.diag([0., wall, wall, wall, 0.])
        empty += g*(np.diag(np.ones(4), 1)+np.diag(np.ones(4), -1))
        empty_e = np.linalg.eigvalsh(empty)
        hold = math.pi / (empty_e[1]-empty_e[0])
        for label, bias in biases.items():
            rows.append({"wall": wall, "bias_protocol": label, "bias": float(bias),
                         "empty_update_time": hold, "lower_and_upper": solve(wall, bias, hold)})
    return {"units": "hbar=1; g=.4; bias=last reference high-label energy",
            "energy_eigenvalues": energies.tolist(), "energy_gap": float(gap),
            "best_possible_worst_input_upper_bound_two_moments":
                float(4*g*g/(4*g*g+(gap/4)**2)),
            "other_line_upper_bound_at_one_line_bare_compensation":
                float(4*g*g/(4*g*g+(gap/2)**2)), "examples": rows}


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a,b))
    if isinstance(a, (float,int)):
        return math.isclose(a, b, rel_tol=5.e-7, abs_tol=2.e-11)
    return a == b


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    out = Path(__file__).with_name("independent_results.json")
    result = run()
    if cli.parse_args().check:
        assert same(result, json.loads(out.read_text(encoding="utf-8")))
        print("3481 independent check passed")
    else:
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
