"""Repeated visits of the same two fermions to an invariant, finite-axis analyser."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(4)
G = np.eye(3).reshape(-1) / np.sqrt(3)
W = np.kron(I, G[:, None])
Q = np.eye(36) - W @ W.T
U = np.zeros((36, 36))
for d, a, b in itertools.product(range(4), range(3), range(3)):
    outcome = (d, a, b) if d == 0 else (b + 1, a, d - 1)
    U[np.ravel_multi_index(outcome, (4, 3, 3)), 9 * d + 3 * a + b] = 1
SAB = np.eye(9).reshape(3, 3, 9).swapaxes(0, 1).reshape(9, 9)
J1 = (np.eye(9) - SAB) / 2


def equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-13, rtol=0)


def rational(x):
    return str(Fraction(float(np.real(x))).limit_denominator(10000000))


def audit():
    source = json.loads((HERE.parent / "2112" / "results.json").read_text(encoding="utf-8"))
    equal(U.T @ U, np.eye(36))
    M = W.T @ U @ W
    equal(M, np.diag([1, 1 / 3, 1 / 3, 1 / 3]))
    for n in [np.array([0, 1, 0]), np.array([1, 2, -3]) / np.sqrt(14)]:
        nn = np.kron(n, n)
        source_map = np.kron(I, nn[:, None])
        along = np.zeros((4, 4))
        along[1:, 1:] = np.outer(n, n)
        scalar = np.diag([1, 0, 0, 0])
        bright = scalar + along
        dark = I - bright
        b1 = bright / np.sqrt(3)
        b2 = (I - M @ bright) / np.sqrt(3)
        state = source_map
        for k in range(1, 8):
            after = U @ state
            actual = W.T @ after
            expected = b1 if k == 1 else np.linalg.matrix_power(-M, k - 2) @ b2
            equal(actual, expected)
            state = Q @ after
        for phi in [0, np.pi / 2, np.pi, -0.23]:
            phase = np.eye(9) + (np.exp(1j * phi) - 1) * J1
            transition = W.T @ U @ np.kron(I, phase) @ Q @ U @ source_map
            equal(transition @ dark, (1 + np.exp(1j * phi)) * dark / (2 * np.sqrt(3)))
            equal(transition @ bright, b2 @ bright)
        used_no = (nn - G / np.sqrt(3)) / np.sqrt(2 / 3)
        second_fresh_parent = W.T @ U @ np.kron(I, used_no[:, None])
        equal(second_fresh_parent, (along - (I - scalar) / 3) / np.sqrt(2))
    shots = {}
    for visit in [1, 2, 3, 4, 6]:
        dark = Fraction(3, 8) * (1 - Fraction(1, 9) ** (visit - 1))
        parallel = Fraction(1, 3) + Fraction(1, 6) * (1 - Fraction(1, 9) ** (visit - 1))
        singlet = Fraction(1, 3)
        success = (parallel + singlet) / 2
        fidelity = (singlet + (success - singlet) / 2) / success
        shots[str(visit)] = [str(x) for x in (singlet, parallel, dark, success, fidelity)]
    stocks = {label: str(Fraction(data["enough_for_both_working_children"]) / 3)
              for label, data in source["original_four_packet_trials"].items()}
    return {
        "order_for_cumulative": ["singlet", "parallel_triplet", "unknown_dark_triplet",
                                 "bright_original_Bell_with_partner", "conditional_Bell_fidelity"],
        "by_last_allowed_visit": shots,
        "limit_by_same_order": ["1/3", "1/2", "3/8", "5/12", "9/10"],
        "fresh_second_parent_order_singlet_parallel_perpendicular": {
            "first_bright_success_then_old_pair": [rational(x) for x in (1, 1 / 9, 1 / 9)],
            "first_bright_failure_then_old_pair": ["0", "2/9", "1/18"],
            "untouched_aligned_pair": ["1/3", "1/3", "0"]},
        "first_dark_then_second_success_phase_0_pi_over_2_pi": ["1/3", "1/6", "0"],
        "first_dark_then_second_success_per_four_packets_phase_zero": stocks,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    payload = json.dumps(audit(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    target = HERE / "independent_results.json"
    if checking:
        if payload != target.read_text(encoding="utf-8"):
            raise SystemExit("independent result mismatch")
    else:
        target.write_text(payload, encoding="utf-8")
    print(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12])


if __name__ == "__main__":
    main()
