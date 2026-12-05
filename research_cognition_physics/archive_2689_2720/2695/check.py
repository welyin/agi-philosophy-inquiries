"""Check signed cross-source word overlaps on the coherent two-rail task."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


I = np.eye(2, dtype=complex)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def unit(v):
    return v / np.linalg.norm(v)


def word(angle, axis):
    return np.r_[np.cos(angle), np.sin(angle) * unit(np.asarray(axis, dtype=float))]


def matrix(q):
    return q[0] * I + 1j * np.einsum("k,kij->ij", q[1:], PAULI)


def product(q, r):
    a, u = q[0], q[1:]
    b, v = r[0], r[1:]
    return np.r_[a * b - u @ v, a * v + b * u - np.cross(u, v)]


def overlap(u, v):
    return float(np.trace(u.conj().T @ v).real / 2)


def plus_probability(u, v):
    bell = I.reshape(-1) / math.sqrt(2)
    out = (np.kron(u, I) + np.kron(v, I)) @ bell / 2
    return float(np.vdot(out, out).real)


def reconstruct(words):
    scalar = words[:, 0]
    gram = words @ words.T - np.outer(scalar, scalar)
    values, vectors = np.linalg.eigh(gram)
    axes = vectors[:, -3:] * np.sqrt(np.maximum(values[-3:], 0))
    first, second, third = (matrix(q) for q in words[:3])
    signed_from_probe = plus_probability(second @ first, third) - plus_probability(first @ second, third)
    if np.linalg.det(axes[:3]) * signed_from_probe < 0:
        axes[:, 0] *= -1
    return np.column_stack((scalar, axes))


def value(x):
    return round(float(x), 10)


def compute():
    rng = np.random.default_rng(2695)
    angle = np.pi / 12
    basis = np.eye(3)
    a, b, c = [word(angle, axis) for axis in basis]
    reflected = word(angle, -basis[2])
    cases = []
    for z in (c, reflected):
        ab, ba = matrix(a) @ matrix(b), matrix(b) @ matrix(a)
        cab, cba = overlap(ab, matrix(z)), overlap(ba, matrix(z))
        determinant = np.linalg.det([a[1:], b[1:], z[1:]])
        assert abs(cab - cba + 2 * determinant) < 1e-14
        assert abs(2 * plus_probability(ab, matrix(z)) - 1 - cab) < 1e-14
        cases.append(dict(ab=value(cab), ba=value(cba), probe_plus=value(plus_probability(ab, matrix(z)))))
    positive = np.array([np.r_[1., 0., 0., 0.], a, b, c])
    negative = np.array([np.r_[1., 0., 0., 0.], a, b, reflected])
    assert np.allclose(positive @ positive.T, negative @ negative.T)
    assert positive[:, 0].min() > np.cos(np.pi/8) and product(a, b)[0] > np.cos(np.pi/8)

    max_axial = 0.
    for g in np.linspace(-1, 1, 13):
        axis = np.array([g, np.sqrt(max(0, 1-g*g)), 0])
        v = matrix(word(.31, axis))
        u = matrix(word(.23, basis[0]))
        for k in range(-4, 5):
            for ell in range(-3, 4):
                prediction = math.cos(k*.23)*math.cos(ell*.31) + g*math.sin(k*.23)*math.sin(ell*.31)
                real = overlap(np.linalg.matrix_power(u, k), np.linalg.matrix_power(v, ell))
                max_axial = max(max_axial, abs(prediction-real))
    assert max_axial < 1e-12

    max_error = 0.
    operations = {"product": 0, "inverse": 0, "meeting": 0}
    for _ in range(12):
        true = np.array([word(rng.uniform(.12, .25), rng.normal(size=3)) for _ in range(5)])
        words = list(reconstruct(true))
        gates = [matrix(q) for q in true]
        for _ in range(32):
            j, k = rng.integers(len(words), size=2)
            q, r = words[j], words[k]
            u, v = gates[j], gates[k]
            kind = rng.choice(list(operations))
            operations[kind] += 1
            if kind == "product":
                new_word, physical = product(q, r), u @ v
            elif kind == "inverse":
                new_word, physical = q * [1, -1, -1, -1], u.conj().T
            else:
                w = rng.uniform(.2, .8)
                new_word = unit((1-w)*q + w*r)
                block = (1-w)*u + w*v
                physical = block / np.sqrt(overlap(block, block))
            for x, gate in zip(words, gates):
                max_error = max(max_error, abs(new_word @ x - overlap(physical, gate)))
            words.append(new_word)
            gates.append(physical)
    assert max_error < 1e-10

    # Two physical calibrators, expressed in two independent local coordinate files.
    first_axis = unit(rng.normal(size=3))
    q0, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q0[:, 0] *= np.linalg.det(q0)
    def frame(x, y):
        e = unit(x)
        f = unit(y-(e@y)*e)
        return np.column_stack((e, f, np.cross(e, f)))
    second_axis = rng.normal(size=3)
    relative = frame(first_axis, second_axis) @ frame(q0.T@first_axis, q0.T@second_axis).T
    assert np.linalg.norm(relative - q0) < 1e-13

    determinant = abs(np.linalg.det(np.array([a[1:], b[1:], c[1:]])))
    n = math.ceil(2*math.log(4/.01)/(.9*determinant)**2)
    scalar = Fraction(63, 65)
    atten_sq = 1/(2*(1+scalar))
    assert atten_sq == Fraction(65, 256)
    for f in (Fraction(65), Fraction(65, 2)):
        assert math.isqrt(f.numerator)**2 != f.numerator or math.isqrt(f.denominator)**2 != f.denominator
    return dict(round=2695, chirality_cases=cases, absolute_triple=value(determinant),
                samples_per_order_sufficient_99pct=n,
                axial_integer_word_tests=13*9*7, max_axial_error_10dp=value(max_axial),
                signed_gram_compiled_tests=operations, max_mixed_word_error_10dp=value(max_error),
                two_calibrator_rotation_error_10dp=value(np.linalg.norm(relative-q0)),
                rational_source_overlap=str(scalar), required_clean_attenuation_squared=str(atten_sq))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = Path(__file__).with_name("results.json")
    computed = compute()
    if args.check:
        assert json.loads(out.read_text(encoding="utf-8")) == computed
    else:
        out.write_text(json.dumps(computed, indent=2) + "\n", encoding="utf-8")
    print("2695 verified", hashlib.sha256(out.read_bytes()).hexdigest()[:12])
