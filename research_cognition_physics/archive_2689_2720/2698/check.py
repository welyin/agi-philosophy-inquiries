"""Verify the unmeasured clean meeting circuit and its worst-case reuse bound."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
EYE = np.eye(2, dtype=complex)
HADAMARD = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def turn(axis, theta):
    axis = np.array(axis) / np.linalg.norm(axis)
    return np.cos(theta) * EYE + 1j * np.sin(theta) * np.einsum("k,kij->ij", axis, PAULI)


def combine(left, right):
    mixer = np.kron(HADAMARD, EYE)
    zero = np.zeros_like(EYE)
    select = np.block([[left, zero], [zero, right]])
    return mixer @ select @ mixer


def sharpen(word):
    source = np.kron(np.kron(HADAMARD, HADAMARD), word)
    signs = np.ones(len(source))
    signs[:2] = -1
    # With P the all-ready projector the reflection is diagonal.
    return -(source * signs) @ (source.conj().T * signs) @ source


def op_norm(matrix):
    return float(np.linalg.norm(matrix, 2))


def verify():
    rng = np.random.default_rng(CFG["seed"])
    errors = []
    rows = []
    for theta in [0.0, 0.69, 1.21, 2 * np.pi / 3]:
        left = turn(rng.normal(size=3), 0.31)
        right = left @ turn(rng.normal(size=3), theta)
        word = combine(left, right)
        amplitude = float(np.cos(theta / 2))
        ideal = (left + right) / (2 * amplitude)
        for level in CFG["physical_levels"]:
            ready = np.eye(len(word), dtype=complex)[:, :2]
            forward = word @ ready - ready @ ideal
            inverse = word.conj().T @ ready - ready @ ideal.conj().T
            mismatch = op_norm(forward)
            predicted = np.sqrt(max(0.0, 2 * (1 - amplitude)))
            errors.extend([abs(mismatch - predicted), abs(op_norm(inverse) - predicted),
                           op_norm(word[:2, :2] - amplitude * ideal)])
            # A later, entangled control determines whether to use the entire circuit.
            # The coherent bypass and the two untouched partner axes stay in the test.
            partner = rng.normal(size=(2, 2, 4)) + 1j * rng.normal(size=(2, 2, 4))
            partner /= np.linalg.norm(partner)
            controlled_difference = forward @ partner[1]
            errors.append(max(0.0, np.linalg.norm(controlled_difference) - predicted))
            rows.append([round(theta, 6), level, round(mismatch, 10)])
            if level < max(CFG["physical_levels"]):
                word = sharpen(word)
                amplitude = amplitude * (3 - amplitude**2) / 2
    stock = []
    # Work with the deficit so near-unit amplitudes survive cancellation.
    deficit = 1 - CFG["relative_half_sum_norm_lower_bound"]
    for level in range(max(CFG["finite_precision_levels"]) + 1):
        if level in CFG["finite_precision_levels"]:
            upper = (4 / 3)**0.5 * (3 / 4)**(2**level / 2)
            clean = (2 * deficit)**0.5
            assert clean <= upper + 1e-15
            stock.append({"level": level, "uses_of_pair_selector": 3**level,
                          "worst_clean_error": float(f"{clean:.9g}"),
                          "proved_bound": float(f"{upper:.9g}")})
        deficit = deficit**2 * (3 - deficit) / 2
    assert max(errors) < 1e-11
    return {"round": CFG["round"], "matrix_cases": rows, "fixed_schedule": stock,
            "max_verification_discrepancy_11dp": round(max(errors), 11)}


def main():
    data = (json.dumps(verify(), indent=2, ensure_ascii=False) + "\n").encode()
    path = HERE / "results.json"
    if "--check" in sys.argv or path.exists():
        assert path.read_bytes() == data
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("2698 verified", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
