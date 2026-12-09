"""Calibrate the sign of real hopping on an actual configuration triangle."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent / "3199/check.py"))


def compute():
    _, sites, edges, _ = OLD["graph"](OLD["INPUT"]["conventional_box"])
    bits = list(map(int, OLD["INPUT"]["expected_final_bits_in_edge_order"]))
    found = []
    for v in range(len(sites)):
        incident = [i for i, ends in enumerate(edges) if v in ends]
        for tri in combinations(incident, 3):
            ones = sum(bits[i] for i in tri)
            if ones not in (1, 2):
                continue
            singleton = int(ones == 1)
            energies = []
            for j in tri:
                changed = bits.copy()
                for i in tri:
                    changed[i] = singleton if i == j else 1 - singleton
                q = OLD["charges"](changed, edges, len(sites))
                energies.append(OLD["energy"](q))
            if energies == [11, 11, 11]:
                found.append([v, list(tri)])
    assert found[0] == [1, [4, 5, 6]] and len(found) == 4
    tri = found[0][1]
    moves = []
    for j in tri:
        s = bits.copy()
        for i in tri:
            s[i] = int(i != j)
        charges = OLD["charges"](s, edges, len(sites))
        assert [charges[k] for k in (3, 6, 34)] == [-2, -2, -2]
        moves.append([charges[k] for k in (36, 32, 37)])
    h = np.ones((3, 3)) - np.eye(3)
    bright = np.ones(3) / np.sqrt(3)
    beta = np.log(2) / 3
    data = {}
    for g in [-1, 1]:
        levels, vectors = np.linalg.eigh(g * h)
        weights = np.exp(-beta * levels)
        p_b = np.dot(weights / weights.sum(), abs(bright @ vectors)**2)
        cold = np.diag((vectors * weights) @ vectors.T) / weights.sum()
        assert np.allclose(cold, 1 / 3)
        assert np.isclose(p_b, {-1: 0.5, 1: 0.2}[g])
        e = -4.0
        rest_inverse = np.linalg.inv(g * h[1:, 1:] - e * np.eye(2))
        data[str(g)] = {"levels_over_abs_g": levels.round(8).tolist(),
                        "thermal_bright_probability": round(float(p_b), 8),
                        "discarded_inverse_offdiag_at_E_minus4": round(float(rest_inverse[0, 1]), 8)}
    return {"isoenergetic_real_triangles": found, "active_neighbor_charges": moves,
            "beta_abs_g": round(float(beta), 10), "sign_tests": data}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = compute()
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8")) == output
    else:
        path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
