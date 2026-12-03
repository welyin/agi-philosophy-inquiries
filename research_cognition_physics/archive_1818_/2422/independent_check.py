"""Count a reversed finite-shell experiment independently of a strain fit."""
import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path


def bin_counts():
    counts = [0] * 17
    for n in range(17):
        counts[n] = sum(1 for _ in combinations(range(16), n))
    return counts


def count_shell(faces, e, bath):
    scalars = {4: [1, 2, 1], 6: [1, 3, 4, 2]}[faces]
    links = {4: [(2, 1)], 6: [(2, 2), (3, 4)]}[faces]

    def count(n):
        return bath[n] if 0 <= n < len(bath) else 0

    scalar = sum(d * count(e-i) for i, d in enumerate(scalars))
    low = sum(d * count(e-s-1) for s, d in links)
    high = sum(d * count(e-s-3) for s, d in links)
    return scalar + 3*low + 105*high, low, high


def calculate():
    bath = bin_counts()
    cases = {}
    pulse = sum([Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)])
    for faces in (4, 6):
        d, low, high = count_shell(faces, 6, bath)
        d2, _, reverse_high = count_shell(faces, 8, bath)
        assert low == reverse_high
        forward = pulse*low/d
        reverse = pulse*reverse_high/d2
        assert d*forward == d2*reverse
        same_e = pulse*high/d
        assert same_e != reverse
        cases[str(faces)] = {
            "E6_dimension": d, "E8_dimension": d2,
            "forward_E6_probe1_to0": str(forward),
            "reverse_E8_probe0_to1": str(reverse),
            "wrong_reverse_E6_probe0_to1": str(same_e),
            "weighted_forward_and_reverse": str(d*forward)}
    eta = Fraction(1, 2)
    # Diagonal-only swaps cannot distinguish these two low-shell preparations.
    aligned = (1+1+2*eta)/2
    assert aligned == Fraction(3, 2)
    return {"round": 2422, "matched_reversal": cases,
            "scaled_rank_one_forward": {"basis": "1", "coherent_plus": str(aligned)},
            "scaled_rank_one_reverse": "1"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    payload = (json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n").encode()
    if args.check or path.exists():
        assert path.read_bytes() == payload
    else:
        path.write_bytes(payload)
    print("2422 independent finite-shell reversal verified")


if __name__ == "__main__":
    main()
