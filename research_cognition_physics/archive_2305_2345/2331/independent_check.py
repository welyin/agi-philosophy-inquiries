"""Named-leaf controllability, exact finite-field rank and fixed-gap return pulses."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np

HERE = Path(__file__).resolve().parent
PRIME = 1009


def product(states):
    out = np.array([1], dtype=np.int64)
    for s in states:
        out = np.kron(out, s)
    return out


def integer_frame():
    s = np.array([0, 1, -1, 0])
    u = np.array([1, 0, 0, 0])
    z = np.array([0, 1, 1, 0])
    d = np.array([0, 0, 0, 1])
    cols = [product([s] * 3)]
    for singlet in range(3):
        col = np.zeros(64, dtype=np.int64)
        for x, y, w in [(u, d, 2), (z, z, -1), (d, u, 2)]:
            factors = [x, y]
            factors.insert(singlet, s)
            col += w * product(factors)
        cols.append(col)
    triplets = [u, z, d]
    top = np.zeros(64, dtype=np.int64)
    for perm in itertools.permutations(range(3)):
        inversions = sum(perm[i] > perm[j] for i in range(3) for j in range(i+1, 3))
        top += (-1)**inversions * product([triplets[k] for k in perm])
    return np.column_stack(cols + [top])


def restricted_swap(cols, a, b, mod=None):
    lifted = cols.reshape((2,)*6 + (5,)).swapaxes(a, b).reshape(64, 5)
    gram = cols.conj().T @ cols
    overlap = cols.conj().T @ lifted
    if mod is not None:
        norms = np.diag(gram)
        np.testing.assert_array_equal(gram, np.diag(norms))
        np.testing.assert_array_equal(cols @ (overlap * (24 // norms)[:, None]), lifted * 24)
        inv = np.array([pow(int(v), -1, mod) for v in norms])
        return (inv[:, None] * overlap) % mod
    return np.linalg.solve(gram, overlap)


def lie_rank(generators):
    n = len(generators[0])
    basis = []
    pivots = [{}, {}]
    def insert(phase, matrix):
        vector = matrix.reshape(-1).copy() % PRIME
        table = pivots[phase]
        for p, row in sorted(table.items()):
            vector = (vector - vector[p] * row) % PRIME
        nz = np.flatnonzero(vector)
        if len(nz):
            p = int(nz[0])
            vector = (vector * pow(int(vector[p]), -1, PRIME)) % PRIME
            table[p] = vector
            basis.append((phase, vector.reshape(n, n)))
    for g in generators:
        insert(1, g - (int(np.trace(g)) * pow(n, -1, PRIME) % PRIME) * np.eye(n, dtype=np.int64))
    for idx, (phase, left) in enumerate(basis):
        for other, right in basis[:idx]:
            insert((phase + other) % 2, left @ right - right @ left)
    return [len(pivots[0]), len(pivots[1])]


def evolution(h, t):
    energies, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j * t * energies)) @ vectors.conj().T


def run():
    original = runpy.run_path(str(HERE.parent / '../archive_2268_2304/2283' / 'check.py'))['physical_basis']()
    integer = integer_frame()
    normalized = integer / np.linalg.norm(integer, axis=0)
    np.testing.assert_allclose(np.abs(original.conj().T @ normalized), np.eye(5), atol=2e-15)
    pairs = [(0, 2), (2, 4)]
    modular = [restricted_swap(integer, *pair, mod=PRIME) for pair in pairs]
    counts = np.diag([0, 2, 2, 2, 3])
    physical_counts = sum((np.eye(5) + restricted_swap(original, j, j+1))/2 for j in [0, 2, 4])
    np.testing.assert_allclose(physical_counts, counts, atol=2e-15)
    ranks = dict(code=lie_rank([s[1:4, 1:4] for s in modular]), bare_five=lie_rank(modular),
                 five_with_dimer_drift=lie_rank(modular + [counts]))
    contacts = [restricted_swap(original, *pair)/2 - np.eye(5)/4 for pair in pairs]
    ka, kb = (k[1:4, 1:4] for k in contacts)
    np.testing.assert_allclose(4*ka, [[0,1,0],[1,0,0],[0,0,-2]], atol=2e-15)
    np.testing.assert_allclose(4*kb, [[-2,0,0],[0,0,1],[0,1,0]], atol=2e-15)
    np.testing.assert_array_equal(ranks['code'], [3,5])
    np.testing.assert_array_equal(ranks['bare_five'], [1,3])
    drift = 16 * counts
    period = 2*np.pi/16
    theta = 2*np.pi
    rows = []
    for cycles in [32, 128, 1111]:
        delta = theta / (4*cycles)
        item = {}
        for key, contact in zip(['AB','BC'], contacts):
            idle = evolution(drift, period/4 - delta)
            on = evolution(drift + contact, delta)
            real = np.linalg.matrix_power(idle @ on, 4*cycles)
            ref = evolution(contact * (np.diag(counts)[:,None] == np.diag(counts)[None,:]), theta)
            err = np.linalg.norm(real - ref, 2)
            leak = np.linalg.norm(real[[0,4],1:4], 2)**2
            item[key] = [round(err,10), round(leak,12)]
        bound = (0.75*theta)**2/(2*cycles)
        assert all(value[0] <= bound for value in item.values())
        rows.append(dict(cycles=cycles, elapsed_Jt_over_hbar=round(cycles*period,8),
                         on_width_Jt_over_hbar=round(delta,10), error_bound=round(bound,10),
                         switches=8*cycles, exact_norm_error_and_max_code_leakage=item))
    return dict(round=2331, prime=PRIME, ranks_real_skew_then_imaginary_symmetric=ranks,
                bare_swap_spectrum_on_code_over_J=[-.5,-.25,.25], fixed_gap_return=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    content = json.dumps(run(), ensure_ascii=False, indent=2) + '\n'
    out = HERE / 'independent_results.json'
    if args.check:
        assert out.read_text(encoding='utf-8') == content
    else:
        out.write_text(content, encoding='utf-8')
    print('2331 independent', hashlib.sha256(content.encode()).hexdigest()[:12])
