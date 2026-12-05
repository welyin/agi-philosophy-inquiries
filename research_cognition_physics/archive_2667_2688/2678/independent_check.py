"""Compression on a sharp panel and a target-dependent, heralded phase supply."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def same(a, b):
    assert np.linalg.norm(a - b) < 1e-10


def projector(vector):
    return np.outer(vector, vector.conjugate())


def compress(operators):
    weights = np.ones(len(operators))
    while True:
        active = np.flatnonzero(weights > 1e-13)
        matrix = np.column_stack([operators[i].real.ravel() for i in active])
        imag = np.column_stack([operators[i].imag.ravel() for i in active])
        matrix = np.vstack((matrix, imag))
        _, singular, right = np.linalg.svd(matrix, full_matrices=True)
        rank = int(sum(singular > 1e-12))
        if rank == len(active):
            return weights
        null = right[rank]
        candidates = np.flatnonzero(null > 1e-13)
        assert len(candidates)
        amount = np.min(weights[active[candidates]] / null[candidates])
        weights[active] -= amount*null
        assert weights.min() > -1e-10
        weights[weights < 1e-13] = 0.


def panel():
    vectors = np.eye(4)
    pairs = []
    effects = []
    # Programs 0 and 1 select respectively Z and X on the data.
    # Each joint effect has both programme sectors, including cross terms.
    for a in range(2):
        for b in range(2):
            for r in range(11):
                phase = np.exp(2j*np.pi*r/11)
                v = vectors[a]+phase*(vectors[2]+(-1)**b*vectors[3])/np.sqrt(2)
                effects.append(projector(v)/22)
                pairs.append((a, b))
    weights = compress(effects)
    assert np.count_nonzero(weights) <= 16
    for group in [np.ones(len(effects)), weights]:
        total = sum(w*effect for w, effect in zip(group, effects))
        same(total, np.eye(4))
        for j in (0, 1):
            select = sum(w*effect for w, effect, bits in zip(group, effects, pairs)
                         if bits[j] == 0)
            block = select[2*j:2*j+2, 2*j:2*j+2]
            same(block, np.diag([1, 0]) if j == 0 else np.ones((2, 2))/2)
    return {"raw_positive_effects": 44, "compression_size_cap": 16,
            "checked_programs": 2}


def phase_gate(angle):
    return np.diag([1, np.exp(1j*angle)])


def adaptive(theta, n):
    cnot = np.eye(4)[[0, 1, 3, 2]]
    positive = np.ones((2, 2))/2
    intended = phase_gate(theta)
    target = intended.conj().T @ positive @ intended
    prefix = np.eye(2)
    effect = np.zeros((2, 2), complex)
    overlap = 1.
    for step in range(n):
        angle = theta * 2**step
        program = np.array([1., np.exp(1j*angle)])/np.sqrt(2)
        embed = np.kron(np.eye(2), program[:, None])
        transfer = cnot @ embed @ prefix
        success = transfer[::2]
        prefix = transfer[1::2]
        probability = 2**(-step-1)
        same(projector(success.ravel()), probability*projector(intended.ravel()))
        same(prefix.conj().T @ prefix, probability*np.eye(2))
        effect += success.conj().T @ positive @ success
        overlap *= abs(np.sum(program)/np.sqrt(2))
    effect += prefix.conj().T @ positive @ prefix
    error = np.linalg.norm(effect-target, 2)
    same(error, 2**(-n)*abs(np.sin(2**(n-1)*theta)))
    same(overlap, abs(np.sin(2**(n-1)*theta) / (2**n*np.sin(theta/2))))
    # On a maximally entangled mother, outcome-labelled steering trace
    # distance equals tr|A-B|/2, which here is the operator norm.
    same(error, np.linalg.norm(effect-target, "nuc")/2)
    return [n, 2**(-n), round(float(error), 10), round(float(overlap), 10)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = {"sharp_panel_compression": panel(),
              "theta_radians": 0.71,
              "n_failure_effect_error_program_overlap_with_zero":
                  [adaptive(0.71, n) for n in (1, 2, 4, 8, 12)]}
    data = (json.dumps(report, indent=2, allow_nan=False)+"\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert data == path.read_bytes()
    else:
        path.write_bytes(data)
        print(data.decode("utf-8"))
    print("2678 independent PASS", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
