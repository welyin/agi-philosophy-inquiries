"""Verify the two real cycles, local signs, and two-particle energy readouts."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
GRAPH = runpy.run_path(str(HERE / DATA["original_graph"]))


def through_cycle(vertices):
    return zip(vertices, vertices[1:] + vertices[:1])


def face_cycles(neighbors):
    faces = set()

    def visit(path):
        if len(path) == 6:
            if path[0] in neighbors[path[-1]] and path[1] < path[-1]:
                faces.add(tuple(path))
            return
        for neighbor in neighbors[path[-1]]:
            if neighbor > path[0] and neighbor not in path:
                visit(path + [neighbor])

    for site in range(len(neighbors)):
        visit([site])
    return sorted(faces)


def graph_readouts():
    _, coords, edges, neighbors = GRAPH["graph"](DATA["box"])
    edge_ids = {tuple(sorted(edge)): i for i, edge in enumerate(edges)}

    def mask(cycle):
        return sum(1 << edge_ids[tuple(sorted(edge))] for edge in through_cycle(cycle))

    def periods(cycle):
        totals = [sum((coords[b][d] - coords[a][d] + 4) % 8 - 4
                      for a, b in through_cycle(cycle)) for d in range(3)]
        assert all(v % 8 == 0 for v in totals)
        return [v // 8 for v in totals]

    faces = face_cycles(neighbors)
    assert len(faces) == 128
    bare = DATA["contractible"]
    wrapped = DATA["winding"]
    assert periods(bare) == [0, 0, 0] and periods(wrapped) == [1, 0, 0]
    cuts = [sum(1 << i for i, (u, v) in enumerate(edges)
                if abs(coords[u][d] - coords[v][d]) > 4) for d in range(3)]
    assert all((mask(face) & cut).bit_count() % 2 == 0 for cut in cuts for face in faces)
    face_masks = [mask(face) for face in faces]
    decomposition = next((i, j) for i, j in combinations(range(len(faces)), 2)
                         if face_masks[i] ^ face_masks[j] == mask(bare))
    assert all((mask(bare) & cut).bit_count() % 2 == 0 for cut in cuts)
    assert [(mask(wrapped) & cut).bit_count() % 2 for cut in cuts] == [1, 0, 0]
    return {"two_actual_faces_for_contractible_loop": [faces[i] for i in decomposition],
            "winding_of_test_loop": periods(wrapped), "size_of_x_cut": cuts[0].bit_count(),
            "all_three_cut_weights": [cut.bit_count() for cut in cuts],
            "test_loop_x_cut_crossings": (mask(wrapped) & cuts[0]).bit_count()}


def energy(length, number, phi, fermion):
    basis = [s for s in range(1 << length) if s.bit_count() == number]
    index = {s: i for i, s in enumerate(basis)}
    h = np.zeros((len(basis), len(basis)), dtype=complex)
    for row, s in enumerate(basis):
        for v in range(length):
            u = (v + 1) % length
            if not (s >> v & 1) or s >> u & 1:
                continue
            dest = s ^ (1 << v) ^ (1 << u)
            crossing = v == length - 1
            sign = -1 if crossing and fermion and (number - 1) % 2 else 1
            amp = -sign * (np.exp(1j * phi) if crossing else 1)
            h[index[dest], row] += amp
            h[row, index[dest]] += amp.conjugate()
    return np.linalg.eigvalsh(h)


def compute():
    results = graph_readouts()
    charge, modulus = DATA["integer_charge"], DATA["group_order"]
    assert DATA["ring_hopping"] == 1
    spectra = {}
    for k in range(modulus):
        phi = 2 * np.pi * charge * k / modulus
        pair_p = energy(8, 2, phi, True)
        pair_a = energy(8, 2, phi + np.pi, True)
        assert np.allclose(pair_a, energy(8, 2, phi, False))
        assert np.allclose(pair_p, energy(8, 2, phi + np.pi, False))
        dispersion = -2 * np.cos((2 * np.pi * np.arange(8) + phi) / 8)
        exact = sorted(l + r for l, r in combinations(dispersion, 2))
        assert np.allclose(pair_p, exact)
        spectra[k] = [float(pair_p[0]), float(pair_a[0])]
    T = np.array(list(spectra.values()))
    assert np.where(T[:, 0] - min(T[:, 0]) < 1e-9)[0].tolist() == [3, 9]
    assert np.where(T[:, 1] - min(T[:, 1]) < 1e-9)[0].tolist() == [0, 6]
    contrast = T[0] - T[3]
    assert np.allclose(contrast, -contrast[::-1])
    assert np.isclose(contrast[0], 4 * np.cos(np.pi / 8) - 2 - np.sqrt(2))
    assert not np.allclose(energy(8, 1, 0, True), energy(8, 1, np.pi, True))
    p_err = DATA["calibration_example_error_probability"]
    delta = DATA["energy_read_error_per_setting"]
    return {**results,
            "ground_energies_by_k_periodic_then_antiperiodic": T.round(9).tolist(),
            "periodic_winners": [3, 9], "antiperiodic_winners": [0, 6],
            "ground_energy_contrast_k0_minus_k3": contrast.round(9).tolist(),
            "unresolved_equal_mixture_contrast": round(float(contrast.mean()), 9),
            "calibrated_minimum_contrast_after_errors_J":
                round(float((1 - 2 * p_err) * contrast[0] - 2 * delta), 9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    evidence = compute()
    dest = HERE / "results.json"
    canonical = json.loads(json.dumps(evidence))
    if args.check:
        assert json.loads(dest.read_text(encoding="utf-8")) == canonical
    else:
        dest.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
