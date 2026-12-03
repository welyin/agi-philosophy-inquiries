"""Bell contraction with two Shor isometries, including all physical words."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

source = Path(__file__).resolve().parents[1] / "2676" / "check.py"
spec = importlib.util.spec_from_file_location("leaves", source)
leaves = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leaves)
V = leaves.code
support = np.flatnonzero(V[:, 0])
signs = 1-2*leaves.parity
operators = np.array([leaves.I, leaves.X, leaves.Z, leaves.X @ leaves.Z])


def compress(x, z):
    # One matrix V^T X^x Z^z V per row. Sum over the eight populated words.
    target = V[x[:, None] ^ support]
    weight = signs[z[:, None] & support]
    return np.einsum("bsi,bs,sj->bij", target, weight, V[support])


def run():
    # Catalogue all 512*512 possible local Bell strings in bounded batches.
    normal = []
    for x in range(512):
        z = np.arange(512)
        matrix = compress(np.full(512, x), z)
        hits = np.flatnonzero((matrix**2).sum(axis=(1, 2)) > .01)
        normal.extend((x, j) for j in hits)
    assert len(normal) == 1024
    assert all(not any(leaves.syndrome((int(x), int(z)))) for x, z in normal)
    x, z = np.array(normal).T
    clean = compress(x, z)
    ids = np.argmax(abs(np.einsum("bij,kij->bk", clean, operators)), axis=1)
    counts = np.bincount(ids)
    assert counts.tolist() == [256]*4
    # A unique correction table must serve every unknown single-leaf error.
    corrections = np.full((512, 512), -1)
    for ex, ez in leaves.errors:
        px, pz = x ^ ex, z ^ ez
        other = corrections[px, pz]
        assert np.all((other < 0) | (other == ids))
        corrections[px, pz] = ids
        measured = V[px[:, None] ^ ex ^ support]
        weight = signs[pz[:, None] & (support ^ ex)] * signs[ez & support]
        direct = np.einsum("bsi,bs,sj->bij", measured, weight, V[support])/32
        fixed = operators[ids].transpose(0, 2, 1) @ direct
        np.testing.assert_allclose(fixed, fixed[:, 0, 0, None, None]*leaves.I,
                                   atol=1e-14)
        np.testing.assert_allclose(abs(fixed[:, 0, 0]), 1/32, atol=1e-14)
    # Coherent error on leaf 4 coupled to a damping record.
    p = .39
    a = np.sqrt(1-p)
    terms = [[((0, 0), (1+a)/2), ((0, 8), (1-a)/2)],
             [((8, 0), np.sqrt(p)/2), ((8, 8), -np.sqrt(p)/2)]]
    total = 0.
    for terms_k in terms:
        all_words = {(int(i)^ex, int(j)^ez) for (ex, ez), _ in terms_k
                     for i, j in normal}
        px, pz = np.array(sorted(all_words)).T
        received = np.zeros((len(px), 2, 2))
        for (ex, ez), factor in terms_k:
            received += (factor/32*signs[pz & ex, None, None]
                         * compress(px ^ ex, pz ^ ez))
        fixed = operators[corrections[px, pz]].transpose(0, 2, 1) @ received
        np.testing.assert_allclose(fixed, fixed[:, 0, 0, None, None]*leaves.I,
                                   atol=1e-14)
        total += float(np.sum(fixed[:, 0, 0]**2))
    np.testing.assert_allclose(total, 1, atol=1e-14)
    return dict(round=2677, total_bell_words=512**2, clean_by_class=counts.tolist(),
                covered_distinct_words=int((corrections >= 0).sum()),
                checked_pauli_branches=len(normal)*len(leaves.errors),
                damping_corrected_trace=round(total, 10), delivered_bits=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("results.json")
    result = run()
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(2677, hashlib.sha256(path.read_bytes()).hexdigest()[:12], result)
