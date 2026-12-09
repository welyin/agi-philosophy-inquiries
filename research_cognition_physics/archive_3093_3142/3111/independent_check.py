"""Exact positive, impedance-matched spectra and a delayed-pulse holdout."""

import argparse
import itertools
import json
import math
from fractions import Fraction as Q
from pathlib import Path


OUT = Path(__file__).with_name("independent_results.json")
POLES_SQUARED = (2, 3, 4, 5)


def weights(lam):
    return (lam/10, 9*(1-lam)/10, 9*lam/5, 1-lam)


def index(z, strengths):
    return 1 + sum(f/(p-z) for f, p in zip(strengths, POLES_SQUARED))


def group(z, strengths):
    return 1 + sum(f*(p+z)/(p-z)**2 for f, p in zip(strengths, POLES_SQUARED))


def determinant(cols):
    rows = [[Q(1), Q(1, a), Q(1, a-1)] for a in cols]
    return sum(
        (-1)**sum(perm[i] > perm[j] for i in range(3) for j in range(i+1, 3))
        * math.prod(rows[i][perm[i]] for i in range(3))
        for perm in itertools.permutations(range(3)))


def run():
    assert determinant(POLES_SQUARED[:3]) != 0
    table = {}
    for lam in (Q(0), Q(1, 10), Q(9, 10), Q(1)):
        f = weights(lam)
        assert min(f) >= 0 and sum(f) == Q(19, 10)
        assert index(Q(0), f) == Q(3, 2) and index(Q(1), f) == Q(17, 10)
        ng, n2 = group(Q(1), f), index(Q(3, 2), f)
        assert ng == Q(91, 40)+lam/40
        assert n2 == Q(66, 35)+Q(6, 175)*lam
        assert ng == Q(91, 40)+Q(35, 48)*(n2-Q(66, 35))
        delta = 1e-6
        sample = lambda omega: float(omega * index(omega**2, f))
        assert abs((sample(1+delta)-sample(1-delta))/(2*delta)-float(ng)) < 1e-8
        table[str(lam)] = {"residues": list(map(float, f)), "phase_index_at_sqrt1p5": float(n2),
                           "group_index_at_one": float(ng)}
    # With only a lower pole bound, use the first moment and variance of y.
    a, m, ymax = Q(1, 2), Q(7, 5), Q(2)
    low = 1 + a*(2*m*m-m)
    high = low + 2*a*(m-1)*(ymax-m)
    return {"two_frequency_phase_calibration": [1.5, 1.7],
            "high_frequency_oscillator_strength_sum": 1.9,
            "common_pole_frequencies_squared": POLES_SQUARED,
            "group_index_bound_with_only_pole_floor_and_two_phase_data": [float(low), float(high)],
            "positive_family_w_known_four_pole_slots": table,
            "one_meter_delay_difference_ps_lambda_point1_vs_point9":
                round(0.02/299792458*1e12, 6)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    report = run()
    # Normalize tuples into JSON lists for platform-independent equality.
    encoded = json.dumps(report, indent=2) + "\n"
    if args.check:
        if OUT.read_text(encoding="utf-8") != encoded:
            raise SystemExit("3111 independent output mismatch")
        print("3111 independent checks passed")
    else:
        OUT.write_text(encoded, encoding="utf-8")
