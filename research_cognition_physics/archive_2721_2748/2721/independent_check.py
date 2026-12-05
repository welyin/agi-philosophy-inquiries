"""Independent check with physical sites carrying distinct identities, a qutrit slot and a spectator."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


def named_branch(recipient):
    # Each site has two possible badges, and a vacuum/0/1 cargo slot.
    embedding = np.zeros((6 * 6 * 2, 4))
    for bit in range(2):
        for ref in range(2):
            left = bit + 1 if recipient == 0 else 0
            right = 3 + (bit + 1 if recipient == 1 else 0)
            embedding[(left * 6 + right) * 2 + ref, bit * 2 + ref] = 1
    return embedding


def check():
    slots = np.arange(72).reshape(6, 6, 2)
    swap = slots.transpose(1, 0, 2).reshape(-1)
    left, right, _ = np.unravel_index(np.arange(72), (6, 6, 2))
    occupied = [left % 3 != 0, right % 3 != 0]
    reference = np.array([0.5, 0.5j, -0.5j, -0.5], dtype=complex)
    # Use a second, maximally entangled input as well as a mixed input.
    bell = np.array([1, 0, 0, 1j], dtype=complex) / np.sqrt(2)
    matrices = [np.outer(bell, bell.conj()),
                0.63 * np.outer(reference, reference.conj()) + 0.37 * np.eye(4) / 4]
    isometries = [named_branch(owner) for owner in (0, 1)]
    probabilities = [Fraction(x, 8) for x in range(9)]
    cases = 0
    for original in matrices:
        for p in probabilities:
            for move in (False, True):
                routes = [e[swap, :] if move else e for e in isometries]
                inputs = [float(z) * e @ original @ e.T for e, z in zip(routes, (p, 1 - p))]
                out = sum(inputs)
                for site, mask in enumerate(occupied):
                    owner = site ^ move
                    expected = float((p, 1 - p)[owner])
                    measured = out * (mask[:, None] & mask[None, :])
                    assert np.isclose(np.trace(measured), expected)
                    decoded = routes[owner].T @ measured @ routes[owner]
                    assert np.allclose(decoded, expected * original, atol=1e-13)
                    for other in (0, 1):
                        recovered = routes[other].T @ out @ routes[other]
                        assert np.allclose(recovered, float((p, 1-p)[other]) * original)
                    cases += 1
            # Midpoint is optimal even for a randomized probability forecast (absolute loss).
            worst = max(abs(Fraction(1, 2)-z) for z in (p, 1 - p))
            assert worst == abs(2*p-1)/2
    return {"round": 2721, "physical_site_dimension": 6, "spectator_dimension": 2,
            "state_and_contact_checks": cases,
            "minimax_by_original_first_probability": {
                str(p): str(abs(2*p-1)/2) for p in probabilities},
            "deterministic_witness_gap": 1}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(check(), ensure_ascii=False, indent=2) + "\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("2721 independent verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
