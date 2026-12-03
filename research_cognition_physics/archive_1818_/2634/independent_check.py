"""Raw material words and original purifiers supply two independent checks."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def sector_contact(m, three_body_bonus):
    # Columns carry a probe bit and one registered weak index. There are m
    # distinct color addresses and therefore (m+1)! ordered words per column.
    k = m + 1
    left = []
    for probe, target in itertools.product(range(2), repeat=2):
        column = {}
        for w in itertools.permutations([*range(m), 3 + target]):
            sign = (-1) ** sum(i > j for i, j in itertools.combinations(w, 2))
            column[probe, w] = sign
        left.append(column)
    matrix = []
    for ket in left:
        vector = {}
        for (probe, word), sign in ket.items():
            j = next(i for i, a in enumerate(word) if a >= 3)
            new_probe = word[j] - 3
            changed = list(word)
            changed[j] = 3 + probe
            def add(w, amount):
                key = (new_probe, tuple(w))
                vector[key] = vector.get(key, Fraction()) + amount * sign
            add(changed, Fraction(1, 3))
            # The same coherent AB-pair kernel at each address: direct plus
            # an exchanged ordering. On the exterior target the two terms interfere.
            for i in range(k):
                if i == j:
                    continue
                add(changed, Fraction(2, 5))
                swapped = changed.copy()
                swapped[i], swapped[j] = swapped[j], swapped[i]
                add(swapped, Fraction(1, 4))
            for _ in itertools.combinations([i for i in range(k) if i != j], 2):
                add(changed, three_body_bonus)
        projected = [sum((s * vector.get(key, 0) for key, s in basis.items()), Fraction()) / math.factorial(k)
                     for basis in left]
        original_norm = sum(x * x for x in vector.values()) / math.factorial(k)
        assert original_norm == sum(x * x for x in projected)
        matrix.append(projected)
    # A swap times c on two weak bits has triplet-singlet splitting 2c.
    swap = np.eye(4, dtype=int)[[0, 2, 1, 3]]
    c = matrix[0][0]
    assert np.array_equal(np.asarray(matrix, dtype=object), c * swap)
    return 2 * c


def permutation(order):
    return np.eye(8).reshape(2, 2, 2, 8).transpose(*order, 3).reshape(8, 8)


def test_signed(phase):
    # Probe, its old dual in a singlet basis, target, target's old spectator.
    singlet = np.array([[0, 1], [-1, 0]]) / np.sqrt(2)
    target = np.array([[1, -2j], [3j, 1 + 1j]]) / 4
    assert np.isclose(np.linalg.norm(target), 1)
    psi = np.kron(singlet.ravel(), target.ravel()).reshape(8, 2)
    a, v = permutation([2, 1, 0]), permutation([1, 0, 2])
    chi = 1j * (a @ v - v @ a) / np.sqrt(3)
    assert np.isclose(np.linalg.norm(chi, 2), 1)
    unitary = np.cos(phase / 2) * np.eye(8) - 1j * np.sin(phase / 2) * a
    after = unitary @ psi
    back = np.vdot(after, (np.eye(8) - v) @ after / 2).real
    signed = np.vdot(after, chi @ after).real
    assert np.isclose(back, (5 + 3 * np.cos(phase)) / 8)
    assert np.isclose(signed, np.sqrt(3) * np.sin(phase) / 2)
    return (8 * back - 5) / 3 + 1j * 2 * signed / np.sqrt(3)


def run():
    base = [sector_contact(m, Fraction(0)) for m in range(4)]
    rival = [sector_contact(m, Fraction(1, 7)) for m in range(4)]
    assert all(base[m] == base[0] + m * (base[1] - base[0]) for m in range(4))
    assert rival[:2] == base[:2] and rival[3] - base[3] == Fraction(6, 7)
    z = [test_signed(5 * float(h)) for h in base]
    assert abs(z[3] - z[1] ** 3 * z[0].conjugate() ** 2) < 1e-12
    assert abs(test_signed(-0.43) - test_signed(0.43).conjugate()) < 1e-12
    return {"signed_raw_word_splittings": list(map(str, base)),
            "allow_two_color_spectators": list(map(str, rival)),
            "mirror_independent_sine_readout": True,
            "phase_prediction_without_phase_unwrapping": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run()
    filename = ROOT / "independent_results.json"
    if args.check:
        assert report == json.loads(filename.read_text(encoding="utf-8"))
    else:
        filename.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("2634 independent", hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()[:12])
