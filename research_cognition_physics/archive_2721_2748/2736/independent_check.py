"""Test identifiable weighted currents on a figure-eight and a fixed quantum ring."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def incidence(vertices, edges):
    out = np.zeros((vertices, len(edges)))
    for i, (tail, head) in enumerate(edges):
        out[tail, i] = -1
        out[head, i] = 1
    return out


def weighted_ring():
    size, gap, hop = 5, 2.4, 0.37
    sites = np.eye(size)
    edges = [(j, (j + 1) % size) for j in range(size)]
    cut = np.array([0.0, 2, 0, 0, -0.5])
    step = np.roll(np.eye(size), 1, axis=0)
    h = gap * np.eye(size) + hop * (step + step.T)
    projectors = [np.outer(v, v) for v in sites]
    local_energy = [(p @ h + h @ p) / 2 for p in projectors]
    current_n = [1j * hop * (np.outer(sites[a], sites[b])
                             - np.outer(sites[b], sites[a])) for a, b in edges]
    current_h = [(h @ j + j @ h) / 2 for j in current_n]
    assert np.allclose(sum(local_energy), h)
    for i, density in enumerate(local_energy):
        assert np.allclose(1j * (h @ density - density @ h),
                           current_h[(i - 1) % size] - current_h[i])
    energies, partials = [], []
    for sign in [-1, 1]:
        k = sign * 2 * math.pi / size
        state = np.exp(1j * k * np.arange(size)) / math.sqrt(size)
        energy = gap + 2 * hop * math.cos(k)
        assert np.allclose(h @ state, energy * state)
        energies.append([np.vdot(state, op @ state).real for op in local_energy])
        flux = np.array([np.vdot(state, op @ state).real for op in current_h])
        assert np.allclose(flux, -2 * hop * energy * math.sin(k) / size)
        assert abs(flux[1] - flux[-1]) < 1e-12
        partials.append(float(cut @ flux))
    assert np.allclose(energies[0], energies[1])
    assert np.allclose(partials[0], -partials[1])
    return {"sites": size, "common_local_full_energy": round(energies[0][0], 10),
            "weighted_outward_energy_currents": [round(v, 10) for v in partials]}


def evaluate():
    b = incidence(4, [(0, 1), (1, 2), (2, 0), (1, 3), (3, 0)])
    cycles = np.array([[1, 1, 1, 0, 0], [1, 0, 0, 1, 1]]).T
    assert np.allclose(b @ cycles, 0)
    ranks = []
    for meter_edges in [[], [1], [1, 3]]:
        a = np.vstack([b, *[np.eye(5)[e] for e in meter_edges]])
        ranks.append(int(np.linalg.matrix_rank(a)))
    assert ranks == [3, 4, 5]
    assert cycles[1, 1] == 0 and cycles[3, 1] == 1
    # Three physically supplied menu points span R^2, but the measured coordinate
    # uniquely distinguishes them, despite the unmeasured target being nonlinear.
    possible = np.array([[0, 0], [1, 0], [2, 1]])
    assert np.linalg.matrix_rank(possible[1:] - possible[0]) == 2
    assert len(set(possible[:, 0])) == len(possible)

    # A single measured time, drawn independently on each run according to
    # absolute coefficients, estimates summation by parts on a fresh launch.
    p = np.array([0.0, 0.7, -0.4, 0.9, 0.1])
    stocks = np.array([0.1, 0.6, 0.25, 0.3, 0.8, 0.15])
    coeff = np.r_[-p[0], -np.diff(p), p[-1]]
    direct = float(p @ np.diff(stocks))
    assert abs(coeff @ stocks - direct) < 1e-12
    tv = abs(coeff).sum()
    active = np.nonzero(coeff)[0]
    probability = abs(coeff[active]) / tv
    estimate = sum(prob * np.sign(coeff[k]) * tv * stocks[k]
                   for prob, k in zip(probability, active))
    assert abs(direct - estimate) < 1e-12
    return {"round": 2736, "figure_eight_ranks_zero_one_two_private_meters": ranks,
            "stationary_opposite_momenta": weighted_ring(),
            "nonconvex_feasible_set_with_unique_readout": True,
            "weighted_stock_change": round(direct, 10),
            "one_time_estimator_mean": round(estimate, 10),
            "absolute_weight_endpoint_and_total_variation": round(tv, 10)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(evaluate(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("2736 independent verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
