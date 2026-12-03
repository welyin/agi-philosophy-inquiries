"""Small full Hilbert-space witness and a separate multi-batch lower-bound check."""
import argparse
import json
from math import cos, floor, log, pi
from pathlib import Path

import numpy as np


def reflect_ring(vectors, data_bit, all_program_bits):
    ring = [data_bit, *all_program_bits]
    cumulative = vectors.copy()
    order = list(range(vectors.ndim))
    for i, axis in enumerate(ring):
        order[axis] = ring[(i + 1) % len(ring)]
    term = vectors
    for _ in range(1, len(ring)):
        term = term.transpose(order)
        cumulative += term
    return vectors - 2 * cumulative / len(ring)


def joint_check(m, k):
    n = m - 1
    d = 2**k
    # All d input columns are propagated together, through the same returning stock.
    raw = np.zeros((d, 2**n, d))
    raw[:, 0, :] = np.eye(d)
    joint = raw.reshape((2,) * (k + n) + (d,))
    for target in range(k):
        joint = reflect_ring(joint, target, range(k, k + n))
    v = joint.reshape(d, 2**n, d)
    phases = [(-1)**(k - label.bit_count()) for label in range(d)]
    u = np.diag(phases)
    assert np.allclose(v.reshape(-1, d).T @ v.reshape(-1, d), np.eye(d))
    target = np.zeros_like(v)
    target[:, 0, :] = u
    full_error_bound = np.linalg.norm((v - target).reshape(-1, d), ord=2)
    a = v[:, 0, :]
    cp_leak = np.linalg.norm(np.eye(d) - a.T @ a, ord=2)
    business_bound = np.linalg.norm(a - u, ord=2) + cp_leak / 2
    assert full_error_bound <= 2 * k / np.sqrt(m) + 1e-11
    assert business_bound <= 4 * k * k / m + 1e-11
    # Actual reduced Choi outcome for a maximally entangled old partner.
    coeff = v.transpose(0, 2, 1).reshape(d * d, -1) / np.sqrt(d)
    wanted = u.reshape(-1) / np.sqrt(d)
    diff = coeff @ coeff.T - np.outer(wanted, wanted)
    choi_error = np.sum(np.abs(np.linalg.eigvalsh(diff))) / 2
    assert choi_error <= business_bound + 1e-11
    return {"m": m, "clients": k, "choi_half_trace": round(float(choi_error), 10),
            "joint_isometry_error_bound": round(float(full_error_bound), 10)}


def discrimination_check(k, eps):
    batches = floor(0.25 / eps)
    uses = batches * k
    delta = pi / (2 * uses)
    state = np.array([cos(delta / 2), np.sin(delta / 2)])
    u0 = np.diag([-1., 1.])
    u1 = np.eye(2) - 2 * np.outer(state, state)
    rel = u0.T @ u1
    y_plus = np.array([1, 1j]) / np.sqrt(2)
    y_minus = y_plus.conj()
    # Matrix element on a GHZ in the eigenbasis of rel. Include cross terms.
    amplitudes = [np.vdot(a, rel @ b)**uses
                  for a in (y_plus, y_minus) for b in (y_plus, y_minus)]
    assert abs(sum(amplitudes) / 2) < 1e-11
    required = log(1 - (1 - 2 * batches * eps)**2) / (2 * batches * log(cos(delta / 2)))
    return {"clients": k, "eps": eps, "batches": batches,
            "necessary_copies_single_batch_real_lower": round(required, 7)}


def main():
    sample = {"round": 2688, "independent_method": "cyclic axis permutation of every data column",
              "stock_checks": [joint_check(m, k) for m in (2, 4, 8) for k in (1, 2, 3)],
              "orthogonal_tests": [discrimination_check(k, eps) for k in (1, 3, 9)
                                   for eps in (0.125, 0.0625, 0.03125)]}
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    path = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf-8")) == sample
    else:
        path.write_text(json.dumps(sample, indent=2) + "\n", encoding="utf-8")
    print("2688 independent checks:", len(sample["stock_checks"]), len(sample["orthogonal_tests"]))


if __name__ == "__main__":
    main()
