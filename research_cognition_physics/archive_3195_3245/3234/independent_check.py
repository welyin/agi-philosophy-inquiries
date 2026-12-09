"""Same full energy statistics, distinct extractable entanglement on the 3202 material."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def material():
    old = runpy.run_path(str(HERE.parent / "3202" / "check.py"))
    packet, cfg = old["packet"], old["INPUT"]
    na, _, edges, neighbors = packet.graph(packet.INPUT["conventional_box"])
    nums = {tuple(sorted(edge)): i for i, edge in enumerate(edges)}
    loops = old["local_cycles"](na, neighbors, nums)
    chosen = next(loop for loop in loops if list(loop[0]) == cfg["material_hexagon"])
    bits = list(packet.INPUT["expected_final_bits_in_edge_order"])
    a, b = cfg["opening_exchange"]
    bits[a], bits[b] = bits[b], bits[a]
    words = [sum(int(bit) << i for i, bit in enumerate(bits))]
    index = {words[0]: 0}
    hops = []
    for col, word in enumerate(words):
        for _, mask, half in loops:
            if word & mask in (half, mask ^ half):
                target = word ^ mask
                if target not in index:
                    index[target] = len(words)
                    words.append(target)
                hops.append((index[target], col))
    h = np.zeros((len(words), len(words)))
    for row, col in hops:
        h[row, col] -= 1
    assert len(words) == 64 and np.array_equal(h, h.T)
    return h, words, chosen[1], chosen[2]


def analyze():
    h, words, mask, half = material()
    energy, vec = np.linalg.eigh(h)
    ground = vec[:, 0]
    layout = {}
    for i, word in enumerate(words):
        if word & mask in (half, half ^ mask):
            pair = layout.setdefault(word & ~mask, [None, None])
            pair[int(word & mask == half)] = i
    ids = np.array(list(layout.values())).T
    assert ids.shape == (2, 19)
    prob, rotation = np.linalg.eigh(ground[ids] @ ground[ids].T)
    local = np.outer(rotation[:, 0], rotation[:, 0])
    project = np.zeros_like(h)
    for pair in ids.T:
        project[np.ix_(pair, pair)] = local
    assert np.allclose(project @ project, project)
    small = project @ ground
    rest = ground - small
    np.testing.assert_allclose(np.dot(small, small), prob[0])
    state = rest + 1j * small
    coherent = np.outer(state, state.conj())
    tagged = np.outer(small, small) + np.outer(rest, rest)
    np.testing.assert_allclose(coherent.real, tagged, atol=1e-14)
    energy_prob = np.diag(vec.T @ coherent @ vec).real
    np.testing.assert_allclose(energy_prob, np.diag(vec.T @ tagged @ vec), atol=1e-14)
    stored = np.dot(energy_prob, energy) - energy[0]
    cross = small @ h @ rest
    np.testing.assert_allclose(stored, -2 * cross)
    p = np.sum(prob)
    resource = -np.dot(prob, np.log2(prob / p))
    times = {}
    for t in [0, 0.05, 0.15, 0.25, 0.5]:
        step = (vec * np.exp(-1j * t * energy)) @ vec.T
        detector = step.conj().T @ project @ step
        times[str(t)] = [np.trace(detector @ r).real for r in [coherent, tagged]]
    slope = 1j * (h @ project - project @ h)
    slopes = [np.trace(slope @ r).real for r in [coherent, tagged]]
    np.testing.assert_allclose(slopes, [-2 * cross, 0], atol=1e-13)
    works = {}
    for edge in [0, 73]:
        signs = np.array([1 - 2 * ((w >> edge) & 1) for w in words])
        work_op = signs[:, None] * h * signs[None, :] - h
        pair_work = [np.trace(work_op @ r).real for r in [coherent, tagged]]
        np.testing.assert_allclose(*pair_work)
        works[str(edge)] = pair_work[0]
    return dict(states=len(words), gap_g=energy[1]-energy[0],
                small_sector_weight=prob[0], sector_probability=p, resource_ebits_pure=resource,
                success_each=2*prob[0], Bell_fidelity_after_filter=[1, 0.5],
                equal_mean_excitation_g=stored,
                equal_ground_outcome=energy_prob[0], equal_instantaneous_pi_work_g=works,
                P_slope_per_g_over_hbar=slopes, P_at_elapsed_hbar_over_g=times,
                energy_only_entanglement_sufficient_strict_upper_excess_g=prob[0]*(energy[1]-energy[0]))


def clean(v):
    if isinstance(v, dict):
        return {key: clean(value) for key, value in v.items()}
    if isinstance(v, list):
        return [clean(value) for value in v]
    if isinstance(v, int):
        return v
    return round(float(v), 11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = clean(analyze())
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("3234 independent: OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
