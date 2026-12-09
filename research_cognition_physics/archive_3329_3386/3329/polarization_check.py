"""Spin-one matter carried by the spectator-spin successor swaps of round 3329."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SZ = np.diag([1.0, 0.0, -1.0])
UP = np.diag([math.sqrt(2.0)] * 2, 1)
SX = (UP + UP.T) / 2
SY = (UP - UP.T) / (2j)
SINGLET = np.fliplr(np.diag([1.0, -1.0, 1.0])) / math.sqrt(3.0)


def act(state, axes, matrix):
    axes = tuple(axes)
    moved = np.moveaxis(state, axes, tuple(range(len(axes))))
    changed = (matrix @ moved.reshape(matrix.shape[1], -1)).reshape(moved.shape)
    return np.moveaxis(changed, tuple(range(len(axes))), axes)


def total(state, axes, component):
    return sum(act(state, (i,), component) for i in axes)


def casimir(state, axes):
    return sum(total(total(state, axes, s), axes, s) for s in (SX, SY, SZ))


def project(state, axes, j):
    # A polynomial in the exact Casimir on tensor products of spin one.
    if j > len(axes):
        return np.zeros_like(state)
    out = state
    for ell in range(len(axes) + 1):
        if ell != j:
            e = ell * (ell + 1)
            out = (casimir(out, axes) - e * out) / (j * (j + 1) - e)
    return out


def norm2(state):
    return float(np.vdot(state, state).real)


def expect(left, right):
    return float(np.vdot(left, right).real)


def cyclic(state, start):
    order = list(range(start, state.ndim))
    return sum(state.transpose(list(range(start)) + order[i:] + order[:i])
               for i in range(len(order))) / len(order)


def cut_rows(psi, k):
    n = psi.ndim
    j_axis = tuple(range(n - k, n))
    arcs, weights, terms = [], [], []
    for first in range(1, n - k + 1):
        block = list(range(first, first + k))
        rest = [i for i in range(n) if i not in block]
        ordered = psi.transpose(rest + block)
        arcs.append([first + 1, first + k])
        weights.append(norm2(project(ordered, j_axis, 2)))
        terms.append(cyclic(ordered, n - k))
    out = math.sqrt(k) * sum(terms)
    spin = [norm2(project(out, j_axis, j)) for j in range(min(2, k) + 1)]
    assert abs(sum(spin) - norm2(out)) < 1e-10
    return {"arcs_inclusive_1_based": arcs, "tagged_spin2_per_arc": weights,
            "tagged_spin2_mean": sum(weights)/len(weights),
            "coherent_squared_vertex_over_g2_by_spin_from_zero": spin,
            "coherent_total_squared_vertex_over_g2": norm2(out),
            "coherent_conditional_spin2": (spin[2] if k >= 2 else 0) / norm2(out)}, terms


def spin_readout(terms):
    ring = (4, 5)
    rest = (0, 1, 2, 3)
    projected = [project(t, ring, 2) for t in terms]
    a, b = projected[0], projected[2]
    state = (a + b) / math.sqrt(norm2(a + b))
    def swap_pairs(v):
        return v.transpose(2, 3, 0, 1, 4, 5)
    rho = state.reshape(81, 9).conj().T @ state.reshape(81, 9)
    # Indicator masks use the local Sz basis on physical ordered sites.
    coords = 1 - np.indices((3,)*6)
    mz_r = coords[4] + coords[5]
    mz_o = sum(coords[i] for i in rest)
    joint = [[norm2(state[(mz_r == m) & (mz_o == p)])
              for p in range(-2, 3)] for m in range(-2, 3)]
    cov = [expect(total(state, ring, s), total(state, rest, s)) for s in (SX, SY, SZ)]
    entropy = -sum(x * math.log(x) for x in np.linalg.eigvalsh(rho) if x > 1e-10)
    result = {"sum_Jr_Jo_by_xyz": cov, "joint_m_ring_open_minus2_to_plus2": joint,
              "remaining_open_spin2_probability": norm2(project(state, rest, 2)),
              "closed_open_entropy_nats": entropy,
              "normalized_selected_arm_overlap": expect(a, b)/math.sqrt(norm2(a)*norm2(b)),
              "arm_exchange_expectation_coherent": expect(state, swap_pairs(state)),
              "arm_exchange_expectation_dephased": (expect(a, swap_pairs(a)) + expect(b, swap_pairs(b))) / (norm2(a) + norm2(b))}
    assert np.allclose(cov, [-2]*3) and np.allclose(joint, np.fliplr(np.eye(5))/5)
    assert np.isclose(result['arm_exchange_expectation_coherent'], 1)
    assert np.isclose(result['arm_exchange_expectation_dephased'], 0)
    return result


def lift_check():
    # Four active sites: explicitly build every relabeling of each final
    # successor graph and transport its spin tensor to canonical order.
    n, k = 4, 2
    psi = np.multiply.outer(SINGLET, SINGLET)
    target = tuple([0, 1, 2])  # Canonical open cycle includes marker 0.
    rings = (3, 4)
    canonical = (target, rings)
    vectors = []
    for perm in itertools.permutations(range(1, n+1)):
        p = dict(zip((0,)+perm, perm+(0,)))
        for u,v in itertools.combinations(perm, 2):
            new = dict(p)
            new[u],new[v] = p[v],p[u]
            if any(new[x] != cycle[(i+1) % len(cycle)]
                   for cycle in canonical for i,x in enumerate(cycle)):
                continue
            vectors.append(psi.transpose([perm.index(x) for x in range(1,n+1)]))
    # Normalized input orbit 4!, normalized output orbit 4!/2.
    explicit = sum(vectors) / math.sqrt(k)
    row, terms = cut_rows(psi, k)
    compact = math.sqrt(k) * sum(terms)
    err = np.max(np.abs(explicit - compact))
    assert err < 1e-13
    return {"input_orders": math.factorial(n), "representative_microhistories": len(vectors),
            "max_abs_amplitude_difference": float(err), "source4_vertex": row}


def calculate():
    psi = np.multiply.outer(np.multiply.outer(SINGLET, SINGLET), SINGLET)
    assert norm2(casimir(psi, tuple(range(6)))) < 1e-25
    all_lengths = {}
    selected = None
    for k in range(1, 5):
        row, terms = cut_rows(psi, k)
        all_lengths[str(k)] = row
        if k == 2:
            selected = spin_readout(terms)
    assert np.allclose(all_lengths['2']['coherent_squared_vertex_over_g2_by_spin_from_zero'], [128/9, 0, 20/9])
    assert abs(all_lengths['3']['coherent_conditional_spin2']) < 1e-16
    assert np.allclose(all_lengths['4']['coherent_squared_vertex_over_g2_by_spin_from_zero'], [128/27, 1/9, 25/27])
    cells, hop, gap = 12, .5, 1.5
    q = 2*math.pi*np.arange(cells)/cells
    levels = gap + 2*hop*(1 - np.cos(q))
    propagation = []
    for t in (1.5, 3.):
        for d in (1, 2, 3):
            kernel = np.mean(np.exp(1j*(q*d-levels*t)))
            p = float(abs(kernel)**2)
            propagation.append({"time": t, "distance": d, "P_cell_given_emitted_spin2": p,
                                "P_cell_and_mplus2_mminus2_given_emitted_spin2": p/5})
    return {"inputs": {"source_sites": 6, "dimers": [[1,2],[3,4],[5,6]], "single_site_spin": 1,
                       "receiver_spin_preparation": "two independent singlet dimers on four sites",
                       "ring_cells": cells,"spin_independent_hop": hop,"gap_length2": gap},
            "lengths": all_lengths, "spin2_readout": selected,
            "explicit_labeled_orbit_check": lift_check(), "gapful_transport": propagation}


def rounded(value):
    if isinstance(value, float):
        return round(value, 12) if abs(value) > 5e-13 else 0.0
    if isinstance(value, list):
        return [rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = rounded(calculate())
    path = HERE / 'polarization_results.json'
    if args.check:
        if result != json.loads(path.read_text(encoding='utf-8')):
            raise SystemExit('polarization results differ')
        print('polarization results verified')
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
