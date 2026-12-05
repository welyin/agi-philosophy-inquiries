"""Recompute the physical edge fringes and the sharp single-port stability bound."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
TOL = 2e-12


def edges(length, with_reference):
    for word in range(2**length):
        for j in range(length - 1):
            pair = (word >> j) & 3
            if pair == 1:
                yield word, word ^ (3 << j), "move"
        if with_reference and word & 1 == 0:
            yield word, word + 1, "port"


def graph_data(length, with_reference):
    size = 2**length
    adjacency = [[] for _ in range(size)]
    for left, right, _ in edges(length, with_reference):
        adjacency[left].append(right)
        adjacency[right].append(left)
    diameter = 0
    components = set()
    for start in range(size):
        distance = {start: 0}
        queue = deque([start])
        while queue:
            here = queue.popleft()
            for dst in adjacency[here]:
                if dst not in distance:
                    distance[dst] = distance[here] + 1
                    queue.append(dst)
        components.add(frozenset(distance))
        diameter = max(diameter, max(distance.values()))
    return len(components), diameter


def measured_slope(left, right, exposure):
    # Balanced exchange and its inverse on the two equal-total material arms.
    beam = np.array([[1, -1j], [-1j, 1]], dtype=complex) / np.sqrt(2)
    source = np.diag(np.exp(-1j * exposure * np.array([left, right])))
    quadratures = []
    for angle in (0.0, np.pi / 2):
        phase = np.diag([1.0, np.exp(1j * angle)])
        out = beam.conj().T @ phase @ source @ beam[:, 0]
        quadratures.append(float(abs(out[0])**2 - abs(out[1])**2))
    observed = np.angle(complex(*quadratures)) / exposure
    assert abs(observed - (right - left)) < TOL
    return observed


def weighted(word, coefficients):
    return sum(a * ((word >> i) & 1) for i, a in enumerate(coefficients))


def transport_data(length):
    components, diameter = graph_data(length, True)
    fixed_components, _ = graph_data(length, False)
    assert (components, fixed_components) == (1, length + 1)
    expected = length * (length + 1) // 2
    assert expected == diameter
    weights = list(range(1, length + 1))
    error = SPEC["edge_error"]
    defects = [error * weighted(x, weights) for x in range(2**length)]
    jumps = [abs(defects[y] - defects[x]) for x, y, _ in edges(length, True)]
    assert all(abs(j - error) < TOL for j in jumps)
    radius = (max(defects) - min(defects)) / 2
    assert abs(radius - expected * error / 2) < TOL
    return {"sites": length, "sector_components": fixed_components,
            "joined_diameter": diameter, "saturating_operator_radius": radius}


def sources():
    q = SPEC["regional_coefficients"]
    m = len(q)
    gamma, shift, time = (SPEC[k] for k in
                          ("gamma", "unknown_reference_shift", "exposure"))
    actual = np.array([weighted(x, q) for x in range(2**m)])
    count = np.array([x.bit_count() for x in range(2**m)])
    altered = actual + gamma * count * (count-1) / 2
    recorded = {"move": [], "port": []}
    for x, y, kind in edges(m, True):
        baseline = measured_slope(actual[x], actual[y], time)
        hidden = measured_slope(altered[x], altered[y], time)
        recorded[kind].append(abs(hidden - baseline))
        left = actual[x] + shift * count[x] + (shift if kind == "port" else 0)
        right = actual[y] + shift * count[y]
        assert abs(measured_slope(left, right, time) - baseline) < TOL
    assert max(recorded["move"]) < TOL
    assert abs(max(recorded["port"])-(m-1)*gamma) < TOL
    # Compute--phase--uncompute with a logical meter entangled only transiently.
    rng = np.random.default_rng(2729)
    ket = rng.normal(size=(2**m, 3)) + 1j*rng.normal(size=(2**m, 3))
    ket /= np.linalg.norm(ket)
    joint = np.zeros((2**m, 2, 3), complex)
    joint[:, 0, :] = ket
    for j, coef in enumerate(q):
        occ = np.array([(word >> j) & 1 for word in range(2**m)], dtype=bool)
        joint[occ] = joint[occ, ::-1, :]
        joint[:, 1] *= np.exp(-1j * time * coef)
        joint[occ] = joint[occ, ::-1, :]
    assert np.linalg.norm(joint[:, 1]) < TOL
    assert np.linalg.norm(joint[:, 0] - np.exp(-1j*time*actual)[:, None]*ket) < TOL
    return {"samples": {k: len(a) for k, a in recorded.items()},
            "interior_slope_change": round(max(recorded["move"]), 8),
            "port_max_slope_change": round(max(recorded["port"]), 8),
            "joint_linear_drift_and_reference": "all fringes identical",
            "coherent_latch_cleaned_and_old_partner_preserved": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    result = {"round": 2729, "graph_tests": [transport_data(m) for m in SPEC["lengths"]],
              "sources": sources()}
    data = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()
    path = HERE / "results.json"
    if options.check:
        assert data == path.read_bytes()
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("2729 verified", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
