"""Evaluate transport receipts directly on the two- and three-piece antisymmetric source."""
import argparse
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def clean(x):
    x = round(float(np.real(x)), 11)
    return x if x else 0.0


def pair_readout(ops):
    d = ops[0].shape[0]
    idem = np.eye(d)
    swap = np.eye(d * d).reshape(d, d, d, d).transpose(1, 0, 2, 3).reshape(d*d, d*d)
    state = (np.eye(d*d) - swap) / (d * (d - 1))
    assert np.allclose(sum(k.conj().T @ k for k in ops), idem)
    out = np.zeros_like(state, dtype=complex)
    for k in ops:
        for m in ops:
            pair = np.kron(k, m)
            out += pair @ state @ pair.conj().T
    plus = np.trace((np.eye(d*d) + swap) @ out).real / 2
    sigma = sum(k @ k.conj().T for k in ops) / d
    choi = sum(np.outer(k.ravel(), k.ravel().conj()) for k in ops) / d
    sum_defects = 1 - np.trace(choi @ choi).real + np.trace(sigma @ sigma).real - 1/d
    assert abs(sum_defects - 2 * (d - 1) * plus / d) < 1e-12
    return dict(pair_even=clean(plus), choi_purity=clean(np.trace(choi @ choi)),
                marginal_purity=clean(np.trace(sigma @ sigma)))


def orth(columns):
    q, _ = np.linalg.qr(columns)
    return q


def wedge_vec(columns):
    return np.array([np.linalg.det(columns[list(s)]) for s in combinations(range(6), columns.shape[1])])


def wedge_map(unitary, n):
    sets = list(combinations(range(6), n))
    return np.array([[np.linalg.det(unitary[np.ix_(i, j)]) for j in sets] for i in sets])


def pair_and_packet(input_plane, read_plane, transports, weights):
    s = input_plane.shape[1]
    one = []
    together = []
    for unitary in transports:
        field = read_plane.conj().T @ unitary @ input_plane
        one.append(np.trace(field.conj().T @ field).real / s)
        together.append(abs(np.vdot(wedge_vec(read_plane), wedge_vec(unitary @ input_plane))) ** 2)
        assert np.isclose(together[-1], abs(np.linalg.det(field)) ** 2)
    return clean(weights @ one), clean(weights @ together)


def receiver():
    vs = []
    for z in (0, 1, -1):
        vs.append(wedge_vec(orth(np.kron(np.eye(3), np.array([[1.0],[z]])))))
    vs.append(wedge_vec(np.kron(np.eye(3), np.array([[0.0],[1.0]]))))
    basis = orth(np.column_stack(vs))
    return basis @ basis.conj().T


def ic_projectors(d):
    basis = np.eye(d, dtype=complex)
    vectors = list(basis)
    for i, j in combinations(range(d), 2):
        for phase in (1, 1j):
            vectors.append((basis[i] + phase * basis[j]) / np.sqrt(2))
    projectors = np.array([np.outer(x, x.conj()) for x in vectors])
    assert np.linalg.matrix_rank(projectors.reshape(d*d, -1)) == d*d
    return projectors


def calculate():
    settings = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    d = settings["one_site_dimension"]
    ident = np.eye(d)
    flip = np.kron(np.eye(3), [[0, 1], [1, 0]])
    sign = np.kron(np.eye(3), np.diag([1, -1]))
    k0 = ident.copy()
    k0[-1,-1] = np.sqrt(0.6)
    k1 = np.zeros((d,d))
    k1[0,-1] = np.sqrt(0.4)
    channels = [[ident], [np.sqrt(0.65)*ident, np.sqrt(0.35)*sign],
                [ident / np.sqrt(2), flip / np.sqrt(2)], [k0,k1]]
    pair_table = {tag: pair_readout(k) for tag, k in zip(settings["independent_channel_examples"], channels)}
    weights = np.array(settings["branch_weights"])
    weak_plane = np.kron(np.eye(3), np.array([[1],[0]]))
    color_plane = np.kron(np.array([[1],[0],[0]]), np.eye(2))
    half = np.array([[1, -1],[1, 1]]) / np.sqrt(2)
    color_half = np.eye(3)
    color_half[:2,:2] = half
    color_flip = np.eye(3)[[1,0,2]]
    fixed = np.kron(color_half, half)
    mixture = [ident, np.kron(color_flip, np.array([[0,1],[1,0]]))]
    mixed_weak = pair_and_packet(weak_plane, weak_plane, mixture, weights)
    mixed_color = pair_and_packet(color_plane, color_plane, mixture, weights)
    fixed_weak = pair_and_packet(weak_plane, weak_plane, [fixed], np.array([1]))
    fixed_color = pair_and_packet(color_plane, color_plane, [fixed], np.array([1]))
    assert mixed_weak == mixed_color == (0.5, 0.5)
    assert fixed_weak == (0.5, 0.125) and fixed_color == (0.5, 0.25)
    p = receiver()
    outsider = np.eye(d)
    outsider[[2,3]] = outsider[[3,2]]
    links = {}
    for tag, u in (("factor_preserving", fixed), ("conditional_flip_at_one_color", outsider)):
        m = wedge_map(u, 3)
        same = np.trace(p @ m @ p @ m.conj().T).real / 20
        links[tag] = clean(same)
    assert np.isclose(links["factor_preserving"], 0.2) and links["conditional_flip_at_one_color"] < 0.2
    ic_sizes = [len(ic_projectors(n))**2 for n in (2,3)]
    q = settings["independently_bounded_symmetric_pair_fraction"]
    tail = min(1.0, 2*(d-1)*q)
    bound = min(1.0, tail / 2 + 1 - math.sqrt(1-tail))
    return dict(iid_channel_checks=pair_table, reciprocal_receipts=links,
                fixed_weak_one_three=fixed_weak, random_weak_one_three=mixed_weak,
                fixed_color_one_two=fixed_color, random_color_one_two=mixed_color,
                input_plane_preparation=[1/math.comb(d,3), clean(1/math.comb(d,2))],
                weak_and_color_IC_setting_counts=ic_sizes, half_diamond_upper=clean(bound))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = json.dumps(calculate(), indent=2, sort_keys=True) + "\n"
    target = HERE / "results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != raw:
            raise SystemExit("Stored results differ.")
    else:
        with target.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(raw)
    print("2576 main", hashlib.sha256(raw.encode()).hexdigest()[:12])
