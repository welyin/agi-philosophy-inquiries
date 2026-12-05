"""Exact rational local Hankel matrices and dyadic phase extraction from full receipts."""
import hashlib
import json
import sys
from fractions import Fraction
from math import cos, prod, sin
from pathlib import Path


def rank_determinant(matrix):
    rows = [list(row) for row in matrix]
    rank = 0
    det = Fraction(1)
    for col in range(len(rows[0])):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        if pivot != rank:
            rows[rank], rows[pivot] = rows[pivot], rows[rank]
            det *= -1
        factor = rows[rank][col]
        det *= factor
        for i in range(rank + 1, len(rows)):
            scale = rows[i][col] / factor
            rows[i] = [a - scale*b for a, b in zip(rows[i], rows[rank])]
        rank += 1
    return rank, det if rank == len(rows) else Fraction(0)


def coin_demo(size):
    us = [1 + Fraction(i, 60) for i in range(size)]
    vs = [1 + Fraction(j, 70) for j in range(size)]
    def matrices(u, v):
        p, q = u / (1 + u), v / (1 + v)
        raw = p * q
        accepted = raw + (1 - p)*(1 - q)
        assert accepted >= Fraction(1, 2)
        assert raw/accepted == u*v/(1 + u*v)
        return raw, accepted, raw / accepted
    triples = [[matrices(u, v) for v in vs] for u in us]
    ranks, determinant = [], None
    for field in range(3):
        values = [[cell[field] for cell in row] for row in triples]
        rank, determinant = rank_determinant(values)
        ranks.append(rank)
    a = [1/u for u in us]
    exact = prod(vs) * prod(
        (a[j]-a[i])*(vs[j]-vs[i]) for i in range(size) for j in range(i+1, size)
    ) / prod(x+y for x in a for y in vs)
    assert determinant == exact and determinant
    assert ranks == [1, min(2, size), size]
    return ranks


def extract_phase():
    shift = .12
    count = 0
    for t in [-.3, -.07, .19, .32]:
        for j in range(1, 11):
            def last_meeting(known):
                angle = (t/(2**(j-1)) + known) / 2
                return (1 + cos(angle)) / 2
            recovered = complex(2*last_meeting(0) - 1,
                                (last_meeting(-2*shift)-last_meeting(2*shift))/sin(shift))
            expected = complex(cos(t/2**j), sin(t/2**j))
            assert abs(recovered - expected) < 5.e-15
            count += 1
    return count


def run():
    return {"round": 2720,
            "columns": ["joint_confirmed_and_positive", "confirm", "positive_given_confirm"],
            "exact_rational_ranks_by_grid_size": {n: coin_demo(n) for n in range(2, 11)},
            "uniform_retry_tail_upper_at_20": "1/1048576",
            "dyadic_full_receipt_extractions": extract_phase()}


if __name__ == "__main__":
    raw = json.dumps(run(), ensure_ascii=False, indent=2) + "\n"
    target = Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert target.read_text(encoding="utf8") == raw
    else:
        target.write_bytes(raw.encode("utf8"))
    print("2720 independent PASS", hashlib.sha256(raw.encode()).hexdigest()[:12])
