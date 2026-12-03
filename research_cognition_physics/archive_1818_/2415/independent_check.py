"""Two chiral streams: an exact two-moment ambiguity and a finite interval holdout."""

from fractions import Fraction as F
from hashlib import sha256
from math import log, sinh, sqrt, tanh
from pathlib import Path
import argparse
import json

CHARGES = (1, 2)
PAIR_A = (F(5, 2), F(1))
PAIR_B = (F(1, 2), F(2))


def moments(temperatures, charges=CHARGES):
    return tuple(sum(c*t**p for c, t in zip(charges, temperatures)) for p in (1, 2))


def finite_slope(temperatures, length, charges=CHARGES):
    # Return L d(S/k_B)/dL. length = pi k_B T_unit L/(hbar v).
    return sum(c*length*t/tanh(length*t) if t else c
               for c, t in zip(charges, temperatures)) / 6


def entropy_increment(temperatures, low, high, charges=CHARGES):
    return sum(c*log(sinh(high*t)/sinh(low*t) if t else high/low)
               for c, t in zip(charges, temperatures)) / 6


def relative_to_vacuum(temperatures, length):
    x = [length*t for t in temperatures]
    dk = sum(c*y*y for c, y in zip(CHARGES, x)) / 36
    ds = sum(c*log(sinh(y)/y) if y else 0 for c, y in zip(CHARGES, x)) / 6
    return [round(v, 11) for v in (dk, ds, dk-ds)]


def temperature_bounds(m1, m2):
    c1, c2 = CHARGES
    total = c1+c2
    mu_lo, mu_hi = [x/total for x in m1]
    sd_lo = sqrt(max(0, m2[0]/total - mu_hi**2))
    sd_hi = sqrt(m2[1]/total - mu_lo**2)
    plus = [(mu_lo+sqrt(c2/c1)*sd_lo,mu_hi+sqrt(c2/c1)*sd_hi),
            (mu_lo-sqrt(c1/c2)*sd_hi,mu_hi-sqrt(c1/c2)*sd_lo)]
    minus = [(mu_lo-sqrt(c2/c1)*sd_hi,mu_hi-sqrt(c2/c1)*sd_lo),
             (mu_lo+sqrt(c1/c2)*sd_lo,mu_hi+sqrt(c1/c2)*sd_hi)]
    return [plus, minus]


def solve():
    m1, m2 = moments(PAIR_A)
    assert (m1, m2) == moments(PAIR_B) == (F(9,2),F(33,4))
    spread = sqrt((sum(CHARGES)*m2-m1**2)/(CHARGES[0]*CHARGES[1]))
    assert abs(spread - 1.5) < 1e-14
    finite = []
    for a in (0.25, 0.5, 1., 1.5, 2., 3., 4.):
        s1, s2 = (finite_slope(pair,a) for pair in (PAIR_A, PAIR_B))
        assert s1 < s2
        finite.append([a, round(s1,11), round(s2,11), round(s2-s1,11)])
    low, high = 1.5, 2.5
    increments = [entropy_increment(t,low,high) for t in (PAIR_A, PAIR_B)]
    epsilon = 0.001
    boxes = temperature_bounds([float(m1)-epsilon,float(m1)+epsilon],
                               [float(m2)-epsilon,float(m2)+epsilon])
    intervals=[]
    for box in boxes:
        lower, upper = zip(*box)
        intervals.append([entropy_increment(lower,low,high),entropy_increment(upper,low,high)])
    gap = intervals[1][0]-intervals[0][1]
    assert gap > 0
    spectral = [relative_to_vacuum(pair,2.) for pair in (PAIR_A, PAIR_B)]
    assert spectral[0][0] == spectral[1][0] and spectral[0][2] > spectral[1][2] > 0
    assert entropy_increment((0.5,2.),low,high,(1,1)) == entropy_increment((2.,0.5),low,high,(1,1))
    return {"source_scalars_M1_M2":list(map(str,(m1,m2))),"central_charges":list(CHARGES),
            "temperature_candidates":[list(map(str,pair)) for pair in (PAIR_A,PAIR_B)],
            "absolute_temperature_difference":spread,"a_and_log_length_slope_A_B_gap":finite,
            "finite_lengths_a":[low,high],"finite_entropy_increments":[round(v,11) for v in increments],
            "normalized_moment_errors_each":epsilon,
            "guaranteed_increment_intervals":[[round(l,11),round(h,11)] for l,h in intervals],
            "maximum_extra_increment_error_per_candidate_strictly_less_than":round(gap/2,11),
            "delta_K_delta_S_relative_entropy_at_a2":spectral}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    check = cli.parse_args().check
    payload = (json.dumps(solve(), ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    target = Path(__file__).with_name("independent_results.json")
    if check or target.exists():
        if target.read_bytes() != payload:
            raise SystemExit("2415 independent results differ")
    else:
        with target.open("xb") as output:
            output.write(payload)
    print("2415 independent", sha256(payload).hexdigest()[:12])
