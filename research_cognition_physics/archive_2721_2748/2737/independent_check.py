"""Independently check the support of actual sequential clock effects."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1.0, -1.0])
PAULI = [X, Y, Z]


def spin(v):
    return sum(c * p for c, p in zip(v, PAULI))


def bloch(matrix):
    return np.array([(np.trace(p @ matrix) / 2).real for p in PAULI])


def signed_matrix(matrix):
    eigenvalues, vectors = np.linalg.eigh(matrix)
    assert np.min(abs(eigenvalues)) > 1e-10
    return (vectors * np.sign(eigenvalues)) @ vectors.conj().T


def effective_for_axis(eta, direction):
    square_roots = [np.diag(np.sqrt([(1+s*eta)/2, (1-s*eta)/2])) for s in [1, -1]]
    controls = [signed_matrix(r @ spin(direction) @ r) for r in square_roots]
    signed_readings = [r @ c @ r for r, c in zip(square_roots, controls)]
    return signed_readings, square_roots


def projection(n, lam):
    axes_squared = np.array([lam**2, lam**2, 1.0])
    if np.sum(n**2 / axes_squared) <= 1 + 1e-14:
        return n
    low, high = 0.0, 1.0
    for _ in range(62):
        mu = (low + high) / 2
        b = axes_squared * n / (axes_squared + mu)
        if np.sum(b**2 / axes_squared) > 1:
            low = mu
        else:
            high = mu
    return axes_squared * n / (axes_squared + (low + high) / 2)


def evaluate():
    eta, g = 0.6, 0.8
    lam = math.sqrt(1 - eta * eta)
    rng = np.random.default_rng(2737)
    maxima = []
    for label, n in [("perpendicular", np.array([1.0, 0, 0])),
                     ("tilted_45", np.array([1.0, 0, 1]) / math.sqrt(2)),
                     ("parallel", np.array([0.0, 0, 1]))]:
        target = projection(n, lam)
        normal = n - target if np.linalg.norm(n - target) > 1e-10 else n.copy()
        normal /= np.linalg.norm(normal)
        h, roots = effective_for_axis(eta, normal)
        after = sum(h)
        assert np.allclose(after, spin(target))
        assert np.allclose(g * (h[0] - h[1]), g * eta * target[2] * I)
        ideal = (I + g * spin(n)) / 2
        fixed = (I + g * after) / 2
        distance = np.linalg.norm(ideal - fixed, 2)
        assert abs(distance - g * np.linalg.norm(n - target) / 2) < 1e-12
        support = math.sqrt(lam**2 * np.dot(normal[:2], normal[:2]) + normal[2]**2)
        for _ in range(100):
            branches = []
            for r in roots:
                matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
                _, basis = np.linalg.eigh(matrix + matrix.conj().T)
                branch = (basis * rng.uniform(-1, 1, 2)) @ basis.conj().T
                branches.append(r @ branch @ r)
            candidate = sum(branches)
            assert np.dot(normal, bloch(candidate)) <= support + 1e-12
            assert np.linalg.norm(ideal - (I + g * candidate) / 2, 2) >= distance - 1e-12
        maxima.append({"axis": label, "minimum_fixed_flag_error": round(float(distance), 10),
                       "optimal_signed_correlation": round(float(g * eta * target[2]), 10)})
    # A physically pre-correlated routing coin can defeat the fixed-on-the-code
    # theorem while a standalone calibration with independent cargo still passes.
    joint = {(s, t): (I + s * eta * Z + t * g * X) / 4
             for s in (-1, 1) for t in (-1, 1)}
    always_early = np.zeros((2, 2), dtype=complex)
    calibration = np.zeros_like(always_early)
    for coin in (-1, 1):
        coin_prob = (1 + g * coin) / 2
        calibration += coin_prob * (I + coin * X) / 2
        for (s, t), effect in joint.items():
            assert min(np.linalg.eigvalsh(effect)) > -1e-12
            prepared_sign = coin * t
            if coin * prepared_sign == 1:
                always_early += coin_prob * effect
    assert np.allclose(calibration, (I + g * X) / 2)
    assert np.allclose(always_early, calibration)
    return {"round": 2737, "early_reader_eta": eta, "flight_reader_g": g,
            "three_fixed_readers": maxima, "arbitrary_biased_effect_trials": 300,
            "unread_joint_routing_coin_allows_zero_error_in_larger_device_class": True,
            "independent_routing_coin_perpendicular_minimum": round(g * (1 - lam) / 2, 10)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(evaluate(), indent=2) + "\n").encode()
    file = HERE / "independent_results.json"
    if args.check:
        assert file.read_bytes() == raw
    else:
        file.write_bytes(raw)
    print("2737 independent verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
