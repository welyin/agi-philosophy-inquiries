"""Project the light spectrum and compute its two independent gauge readouts."""
import argparse
import cmath
import json
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Color dimension, weak dimension, hypercharge (one chiral multiplet).
REPS = {
    "u": (3, 1, F(-2, 3)), "Q": (3, 2, F(1, 6)), "e": (1, 1, F(1)),
    "T": (3, 1, F(-1, 3)), "H": (1, 2, F(1, 2)),
}


def invariant_count(characters, charge, order):
    count = sum((char + charge) % order == 0 for char in characters)
    # Direct finite-group projector, independent of residue histogram.
    trace = sum(cmath.exp(2j * cmath.pi * (char + charge) * j / order)
                for j in range(order) for char in characters) / order
    assert abs(trace - count) < 1e-10
    return count


def indices(rep):
    color, weak, y = REPS[rep]
    return (F(3, 5) * y**2 * color * weak,
            F(color, 2) if weak == 2 else F(0),
            F(weak, 2) if color == 3 else F(0))


def soft_factors(rep):
    color, weak, y = REPS[rep]
    u1 = F(3, 5) * y**2
    return [str(x / u1) for x in (F(4, 3) if color == 3 else 0,
                                  F(3, 4) if weak == 2 else 0, u1)]


def solve(inp):
    n = inp["order"]
    c = inp["ten_extra_characters"]
    h = inp["five_characters"]
    weights = inp["wilson_diag_exponents"]
    pairs = [weights[i] + weights[j] for i, j in combinations(range(5), 2)]
    assert sorted(pairs) == [-4]*3 + [1]*6 + [6]
    m = inp["net_families"]
    rows = {}
    for k in range(1, n):
        charges = dict(u=k*pairs[0], Q=k*(weights[0]+weights[-1]),
                       e=k*pairs[-1], T=k*weights[0], H=k*weights[-1])
        extras = {r: invariant_count(c if r in ("u", "Q", "e") else h, q, n)
                  for r, q in charges.items()}
        # Each extra has a conjugate partner, and the index gives m net families.
        # Indices of d^c and L equal those of T and H.
        b = [F(0), F(-6), F(-9)]
        for rep, extra in extras.items():
            for i, index in enumerate(indices(rep)):
                b[i] += (m + 2*extra) * index
        rows[str(k)] = {"extra_pairs": extras, "b_1_2_3": list(map(str, b)),
                        "difference_slope_ratio": str((b[1]-b[2])/(b[0]-b[1]))
                        if b[0] != b[1] else None}
    target = {r: int(r == "H") for r in REPS}
    hits = [int(k) for k, row in rows.items() if row["extra_pairs"] == target]
    assert hits == [4, 8]
    assert [rows[str(k)]["difference_slope_ratio"] for k in inp["branches"]] == ["5/7", "5/16"]
    return {"all_wilson_choices": rows, "mssm_charged_spectrum_at_k": hits,
            "tree_soft_color_weak_hypercharge_over_hypercharge":
            {r: soft_factors(r) for r in ("H", "T", "Q")}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = solve(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("3161: character projections, spectrum and gauge readouts OK")
    else:
        print(json.dumps(result, indent=2))
