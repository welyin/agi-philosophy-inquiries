"""Exact receipt-minor witnesses and frequency extraction using fixed partner meetings."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def rank_det(rows):
    work = [row.copy() for row in rows]
    rank = 0
    determinant = Fraction(1)
    for c in range(len(work[0])):
        index = next((i for i in range(rank, len(work)) if work[i][c] != 0), None)
        if index is None:
            continue
        if index != rank:
            work[rank], work[index] = work[index], work[rank]
            determinant *= -1
        pivot = work[rank][c]
        determinant *= pivot
        normalized = [entry / pivot for entry in work[rank]]
        for i in range(rank + 1, len(work)):
            factor = work[i][c]
            work[i] = [x - factor * y for x, y in zip(work[i], normalized)]
        rank += 1
    return rank, determinant if rank == len(work) else Fraction(0)


def periodic_receipt(t):
    frequency = SPEC["base_frequency"]
    return 0.5 + np.cos(frequency*t)/3 + np.sin(2*frequency*t)/8


def finite_tables():
    out = []
    for n in SPEC["rank_sizes"]:
        points = [Fraction(2*i - n + 1, 2 * SPEC["grid_denominator"]) for i in range(n)]
        # Points have rational tangents of half angles, so all Ramsey probabilities are rational.
        chart = [((1-x*x)/(1+x*x), 2*x/(1+x*x)) for x in points]
        ramsey = [[(1+a*c+b*d)/2 for c, d in chart] for a, b in chart]
        rational = [[1 / (1 + (t-s)**2) for s in points] for t in points]
        rank_periodic, _ = rank_det(ramsey)
        rank_rational, det = rank_det(rational)
        assert rank_periodic == 3 and rank_rational == n and det > 0
        out.append({"points": n, "ramsey_rank": rank_periodic, "rational_rank": rank_rational,
                    "rational_determinant": str(det),
                    "entry_error_lower_if_rank_smaller": float(det / n**n)})
    return out


def recursive_readout():
    # Three allowed probabilities combine to this example. Sample table uses the same whole receipt.
    omega = SPEC["base_frequency"] * np.arange(-2, 3)
    coefficients = np.array([1j/16, 1/6, 1/2, 1/6, -1j/16])
    shifts = np.array(SPEC["shifts"])
    error = 0.
    cases = 0
    chart_ranks = []
    for j in SPEC["depths"]:
        denominator = 2**j
        evaluation = np.exp(1j * shifts[:, None] * omega[None, :] / denominator)
        assert np.linalg.matrix_rank(evaluation) == len(omega)
        for t in SPEC["late_offsets"]:
            actual = np.array([periodic_receipt((t+b)/denominator) for b in shifts])
            recovered_characters = np.linalg.solve(evaluation, actual) / coefficients
            wanted = np.exp(1j * omega * t / denominator)
            error = max(error, float(np.max(np.abs(recovered_characters - wanted))))
            cases += 1
        # Field-degree example. The original character has the same value on all these lifts.
        k = np.arange(denominator)
        fourier = np.exp(2j*np.pi*np.outer(k, k)/denominator) / np.sqrt(denominator)
        assert np.linalg.norm(fourier @ fourier.conj().T - np.eye(denominator)) < 1e-12
        chart_ranks.append(int(np.linalg.matrix_rank(fourier)))
    assert error < 1e-8
    return {"held_out_receipts": cases*len(shifts), "fractional_lift_ranks": chart_ranks,
            "all_recovered_errors_under_1e-8": True}


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--check", action="store_true")
    check = options.parse_args().check
    result = {"round": 2720, "exact_rank_certificates": finite_tables(),
              "shift_and_half_tests": recursive_readout()}
    destination = HERE / "results.json"
    if check:
        assert json.loads(destination.read_text(encoding="utf-8")) == result
    else:
        destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2720 verified", hashlib.sha256(destination.read_bytes()).hexdigest()[:12])
