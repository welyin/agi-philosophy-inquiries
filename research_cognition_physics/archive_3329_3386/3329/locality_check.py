"""Compare conjugation-invariant cut vertices and a marked-successor readout."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def edges(n, ring):
    if ring:
        return [(i, (i + 1) % n) for i in range(n)]
    return list(itertools.combinations(range(n), 2))


def generators(n, ring):
    pairs = edges(n, ring)
    weight = n / (2 * len(pairs))
    laplacian = np.zeros((n, n))
    for a, b in pairs:
        diff = np.eye(n)[a] - np.eye(n)[b]
        laplacian += weight * np.outer(diff, diff)
    return pairs, weight, laplacian


def fibre_check(n, ring):
    pairs, weight, small = generators(n, ring)
    orbit = list(itertools.permutations(range(n)))
    index = {permutation: k for k, permutation in enumerate(orbit)}
    # Left multiplication permutes output labels of the topology register.
    image = np.zeros((len(orbit), n))
    fibre = np.eye(n)[[p[0] for p in orbit]] / math.sqrt(math.factorial(n - 1))
    for a, b in pairs:
        swap = list(range(n))
        swap[a], swap[b] = b, a
        left = [index[tuple(swap[x] for x in p)] for p in orbit]
        image += weight * (fibre - fibre[left])
    err = float(np.max(np.abs(image - fibre @ small)))
    assert err < 2e-15
    return err


def successor_map(cycles):
    mapping = {}
    for cycle in cycles:
        for x, y in zip(cycle, cycle[1:] + cycle[:1]):
            mapping[x] = y
    return tuple(mapping[i] for i in range(len(mapping)))


def relabel_orbit(cycles, n):
    # The last two labels are distinguished markers which never transpose.
    return sorted({successor_map([[p[x] if x < n else x for x in cycle]
                                  for cycle in cycles])
                   for p in itertools.permutations(range(n))})


def direct_vertex(n, first, k, ring):
    start = [list(range(first)), list(range(first, n))]
    source = relabel_orbit([[n] + start[0], [n + 1] + start[1]], n)
    final = relabel_orbit([[n] + start[0][k:], [n + 1] + start[1], start[0][:k]], n)
    target = set(final)
    pairs, weight, _ = generators(n, ring)
    hits = 0
    for p in source:
        for x, y in pairs:
            q = tuple(y if i == x else x if i == y else i for i in p)
            hits += q in target
    amplitude = -weight * hits / math.sqrt(len(source) * len(final))
    theory = -(first - k) * math.sqrt(k) / (n - 1)
    assert abs(amplitude - theory) < 2e-13
    return amplitude


def predictions(n, ring):
    _, _, small = generators(n, ring)
    energy, states = np.linalg.eigh(small)
    if ring:
        expected = [1 - math.cos(2 * math.pi * m / n) for m in range(n)]
    else:
        expected = [0.] + [n / (n - 1)] * (n - 1)
    assert np.allclose(energy, sorted(expected), atol=1e-13)
    kernel = (states * np.exp(-1j * energy)) @ states.T
    prob = abs(kernel[:, 0]) ** 2
    assert abs(prob.sum() - 1) < 2e-14
    if not ring:
        assert np.allclose(prob[1:], 4 / n**2 * math.sin(n / (2 * (n - 1)))**2)
    return {"gap": float(energy[1]), "arrival_Jt_1": [float(i) for i in prob[:n // 2 + 1]]}


def calculate():
    return {
        "uniform_fibre_errors_6": [fibre_check(6, ring) for ring in (False, True)],
        "direct_open_vertices_6": {
            label: [direct_vertex(6, 3, k, ring) for k in (1, 2)]
            for label, ring in (("complete", False), ("cycle", True))},
        "marked_successor": {str(n): {label: predictions(n, ring)
                                      for label, ring in (("complete", False), ("cycle", True))}
                             for n in (10, 20, 40)},
        "controls": {"mean_total_gate_weight_per_active_label": 1.,
                     "time_in_inverse_rate": 1., "topology_markers_transposed": False,
                     "fibre_preparation": "coherent, equal amplitudes, no which-permutation record",
                     "active_sites": "label readout; cycle adjacency chosen as input"}}


def matches(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(matches(i, j) for i, j in zip(a, b))
    if isinstance(a, (float, int)) and not isinstance(a, bool):
        return math.isclose(a, b, abs_tol=3e-13, rel_tol=1e-9)
    return a == b


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    output = HERE / "locality_results.json"
    data = calculate()
    if parser.parse_args().check:
        assert matches(data, json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("3329 marked successor dynamics, symmetric vertices and finite gaps verified")
