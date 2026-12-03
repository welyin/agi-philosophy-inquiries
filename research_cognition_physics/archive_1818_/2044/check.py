"""Can the original spin contacts prepare a reference without a permutation lottery?"""
import argparse
import itertools
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def inverse(matrix):
    n = len(matrix)
    work = np.column_stack((matrix, np.eye(n, dtype=int))).astype(object)
    work = np.vectorize(F, otypes=[object])(work)
    for j in range(n):
        pivot = next(i for i in range(j, n) if work[i, j])
        work[[j, pivot]] = work[[pivot, j]]
        work[j] /= work[j, j]
        for i in range(n):
            if i != j:
                work[i] -= work[i, j] * work[j]
    return work[:, n:]


def pairings(sites):
    if not sites:
        yield []
        return
    for k in range(1, len(sites), 2):
        for left in pairings(sites[1:k]):
            for right in pairings(sites[k + 1:]):
                yield [(sites[0], sites[k])] + left + right


def bonds(sites, links):
    return np.array([[math.prod(bits[j] - bits[i] for i, j in pairs) for pairs in links]
                     for bits in itertools.product(range(2), repeat=sites)], dtype=int)


def exact_contact_matrices():
    four = list(pairings(list(range(4))))
    six = bonds(6, list(pairings(list(range(6)))))
    b4 = bonds(4, four)
    g4, g6 = b4.T @ b4, (six.T @ six).astype(object) * F(1, 2)
    gram = np.zeros((7, 7), dtype=object)
    gram[:2, :2], gram[2:, 2:] = g4, g6
    dual = inverse(gram)
    upward = []
    for i in range(5):
        old = [s for s in range(6) if s not in (i, 5)]
        out = bonds(6, [[(old[a], old[b]) for a, b in p] + [(i, 5)] for p in four])
        v = inverse(six.T @ six) @ six.T @ out
        assert np.array_equal(six @ v, out)
        w = np.zeros_like(gram)
        w[2:, :2] = v
        upward.append(w)
    return gram, dual, upward


def positive_leading_minors(matrix):
    """Sylvester criterion by fraction-free elimination, no floating eigenvalues."""
    den = math.lcm(*(F(v).denominator for v in matrix.flat))
    a = [[int(v * den) for v in row] for row in matrix]
    assert np.array_equal(matrix, matrix.T)
    previous = 1
    for i in range(len(a)):
        pivot = a[i][i]
        if pivot <= 0:
            return False
        for j in range(i + 1, len(a)):
            for k in range(j, len(a)):
                num = pivot * a[j][k] - a[j][i] * a[i][k]
                assert num % previous == 0
                a[j][k] = a[k][j] = num // previous
        previous = pivot
    return True


def certify_bound():
    gram, dual, upward = exact_contact_matrices()
    q = F(2, 7)
    eye = np.eye(7, dtype=int)
    p6 = np.diag([0, 0] + [1] * 5)
    rho = np.diag([F(1, 4)] * 2 + [F(1, 10)] * 5)
    inner = np.kron(gram, (rho @ dual).T)
    product = np.eye(49, dtype=int)
    overlaps = []
    chosen = CFG["chosen_route_word"]
    for j in chosen:
        w = upward[j]
        down = dual @ w.T @ gram
        pairs = [(1-q, eye-w@down), (1-q, down), (q, p6), (q, w)]
        channel = sum(p * np.kron(dual @ k.T @ gram, k.T) for p, k in pairs)
        assert np.array_equal(inner @ channel, channel.T @ inner)
        product = product @ channel
    for i, j in itertools.combinations(chosen, 2):
        overlap = 2 * (dual @ upward[i].T @ gram @ upward[j])[:2, :2]
        assert all(F(x).denominator == 1 for x in overlap.flat)
        overlaps.append(np.array(overlap, dtype=int).tolist())
    assert overlaps == [[[1, 0], [0, 1]], [[0, -1], [-1, 0]], [[0, -1], [1, -1]]]
    selected = np.column_stack([upward[i][2:, :2] for i in chosen])[:, [0, 1, 2, 3, 5]]
    determinant = sum((-1)**sum(i > j for i, j in itertools.combinations(p, 2))
                      * math.prod(selected[i, k] for i, k in enumerate(p))
                      for p in itertools.permutations(range(5)))
    assert determinant == -1
    rival = [2*(dual @ upward[i].T @ gram @ upward[j])[:2, :2]
             for i, j in itertools.combinations(CFG["comparison_word"], 2)]
    assert all(np.array_equal(x, y) for x, y in zip(
        rival, [np.eye(2), np.array([[-1, 1], [0, 1]]), np.eye(2)]))
    assert np.array_equal(gram[:2, :2] @ rival[1], rival[1].T @ gram[:2, :2])
    centered = product - np.outer(eye.ravel(), rho.ravel())
    limit = F(CFG["strict_cycle_bound_at_two_sevenths"])
    assert positive_leading_minors(limit**2 * inner - centered.T @ inner @ centered)
    return overlaps


def run():
    old = runpy.run_path(str(HERE / CFG["contact"]))
    routes = old["embed_pairs"](runpy.run_path(str(HERE / CFG["boundary"])))
    star = [v for (i, j), v in routes.items() if j == CFG["center_zero_based"]]
    overlaps = certify_bound()
    samples = []
    for fraction in CFG["cell_probabilities"]:
        q = F(fraction)
        pi = 5*q / (2*(1-q) + 5*q)
        rho = np.array([float((1-pi)/2)]*2 + [float(pi/5)]*5)
        channels = []
        for v in star:
            joint = old["contact"](v, math.pi/2).reshape(7, 2, 7, 2)
            ks = [(float(p)**.5)*joint[:, f, :, b] for b, p in enumerate((1-q, q))
                  for f in range(2)]
            s = sum(np.kron(k, k.conj()) for k in ks)
            np.testing.assert_allclose(s @ np.diag(rho).ravel(), np.diag(rho).ravel(), atol=1e-13)
            weights = np.sqrt(np.tile(rho, 7))
            a = weights[:, None] * s.conj().T / weights
            np.testing.assert_allclose(a, a.conj().T, atol=1e-13)
            channels.append(a)
        triples = {}
        for ids in itertools.combinations(range(5), 3):
            a, b, c = (channels[i] for i in ids)
            sv = np.linalg.svd(a @ b @ c, compute_uv=False)
            triples["".join(map(str, ids))] = round(float(sv[1]), 9)
        assert triples["012"] == 1 and triples["014"] < 1
        samples.append(dict(q=fraction, six_equilibrium=str(pi), second_singular_values=triples))
    s = F(CFG["success_retention"])
    accepted = (1+s)/2
    assert F(1, 4)/accepted == F(2, 7)
    return dict(twice_pair_overlaps=overlaps, positive_leading_minors=49,
                rigorous_cycle_bound=CFG["strict_cycle_bound_at_two_sevenths"],
                slots_per_cycle=3, accepted_given_qualified=str(accepted),
                accepted_per_raw_root=str(accepted/4), samples=samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = run()
    path = HERE / "results.json"
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf8")) == data
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print("2044 exact contraction and 30 route words OK")
