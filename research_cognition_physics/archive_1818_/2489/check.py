"""Verify the count page, its two-reference zero, and its optimal old-partner return."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def entropy(probabilities):
    return -sum(p * math.log(p) for p in probabilities if p > 0)


def shells(n, w):
    dims = [math.comb(n, k) for k in range(n + 1)]
    probs = np.array([dim * w**k * (1-w)**(n-k) for k, dim in enumerate(dims)])
    assert abs(sum(probs) - 1) < 1e-13
    remainder = float(probs @ np.log(np.array(dims, dtype=float)))
    assert abs(n * entropy([w, 1-w]) - entropy(probs) - remainder) < 1e-12
    return probs, remainder


def summary(n, w, other):
    pk, remaining = shells(n, w)
    qk, other_remaining = shells(n, other)
    relative_count = float(pk @ np.log(pk / qk))
    relative_pages = n * (w * math.log(w / other) + (1-w) * math.log((1-w) / (1-other)))
    assert abs(relative_count - relative_pages) < 1e-12
    assert abs(remaining - shells(n, 1-w)[1]) < 1e-12
    return {"n": n, "exact_classical_count_values": n+1,
            "bits_fixed_width": n.bit_length(),
            "count_relative_entropy_nat": round(relative_count, 10),
            "old_partner_return_count": round(float(pk @ pk), 12),
            "old_partner_return_full_history": round((w*w + (1-w)**2)**n, 12),
            "mean_retained_entanglement_nat": round(remaining, 10),
            "change_of_conditional_entropy_other_minus_first": round(other_remaining - remaining, 10)}


def enumerate_pair_and_counter(n, w, v):
    # Columns are the two original partners' occupation histories. Complementing the
    # second index keeps the total excitation exactly n for every nonzero amplitude.
    size = 2**n
    mask = size-1
    occupations = np.array([a.bit_count() for a in range(size)])
    amp = np.zeros((size, size))
    pa = w**occupations * (1-w)**(n-occupations)
    qa = v**occupations * (1-v)**(n-occupations)
    for a in range(size):
        amp[a, mask ^ a] = math.sqrt(pa[a])
        assert occupations[a] + occupations[mask ^ a] == n
    pointer = np.zeros(size, dtype=int)
    for j in range(n):
        pointer = (pointer + ((np.arange(size) >> j) & 1)) % (n + 1)
    np.testing.assert_array_equal(pointer, occupations)
    overlaps, leftover = [], 0.0
    for k in range(n+1):
        piece = amp.copy()
        piece[pointer != k] = 0
        pk = np.vdot(piece, piece).real
        overlaps.append(abs(np.vdot(amp, piece))**2)
        eigen = np.linalg.eigvalsh(piece @ piece.T / pk)
        support = eigen[eigen > 1e-12]
        np.testing.assert_allclose(support, np.ones(math.comb(n,k)) / math.comb(n,k))
        leftover += pk * entropy(support)
    np.testing.assert_allclose(sum(overlaps), shells(n,w)[0] @ shells(n,w)[0])
    np.testing.assert_allclose(leftover, shells(n,w)[1])
    # Merge two adjacent counts. Jensen is strict even though the exact count
    # pointer and the coarser pointer share the same fully normalized input.
    bad_pointer = np.minimum(pointer, n-1)
    def relative_after(record):
        p = np.bincount(record, weights=pa)
        q = np.bincount(record, weights=qa)
        return float(p @ np.log(p / q))
    loss = relative_after(pointer) - relative_after(bad_pointer)
    assert loss > 0
    return {"history_dimension": size, "two_counts_merged_D_loss_nat": round(loss, 12),
            "density_matrix_return": round(float(sum(overlaps)), 12)}


def calculate():
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    w, v = data["thermal_bright_fractions"]
    return {"models": [summary(n,w,v) for n in data["counts"]],
            "finite_isometry": enumerate_pair_and_counter(data["small_explicit_history_register"], w, v)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.dumps(calculate(), indent=2) + "\n"
    path = HERE / "results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != data:
            raise ValueError("Count or old-partner statistic changed")
    else:
        path.write_text(data, encoding="utf-8")
    print("2489", hashlib.sha256(data.encode()).hexdigest()[:12])
