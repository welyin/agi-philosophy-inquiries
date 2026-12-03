"""Published Cs timing and an all-herald, loss-inclusive challenge design."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path


def probability_below_five(n, probability):
    return sum(comb(n, k) * probability**k * (1 - probability)**(n-k)
               for k in range(min(4, n) + 1))


def compute():
    delay_us = 20.7
    pulse_us = 0.030
    late_detection = 0.007
    short_limit = 0.060
    p1_example = 0.0001
    # Independent fair secret b makes the desired slot uniform at each herald.
    # False controller can depend arbitrarily on the previous history and on r.
    for r in (0, 1):
        for outcome in ("early", "late", "blank", "double"):
            for bet in (Fraction(1, 2), Fraction(1)):
                factors = []
                for b in (0, 1):
                    requested = ("early", "late")[r ^ b]
                    score = 0 if outcome in ("blank", "double") else (
                        1 if outcome == requested else -1)
                    factors.append(1 + bet * score)
                assert sum(factors) / 2 == 1
    # Design projection: independent identical trials, no wrong slots and
    # one actual conditional rate retained. Other slot's true rate set to zero.
    design_hit = late_detection / 2
    lo, hi = 4, 4096
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if probability_below_five(mid, design_hit) > 0.05:
            lo = mid
        else:
            hi = mid
    assert probability_below_five(lo, design_hit) > 0.05 >= probability_below_five(hi, design_hit)
    return {"round": 2360,
            "original_paper": {"coincidence_CHSH_at_20p7us": [2.31, 0.17],
                "conditional_second_detection_at_zero_and_20p7us": [short_limit, late_detection],
                "long_short_detection_ratio": round(late_detection / short_limit, 10),
                "20p7us_over_30ns": delay_us / pulse_us, "long_scan_trial_period_us": 1.45,
                "max_write_opportunities_in_long_scan_period": 1400},
            "design": {"challenge_slots_us": [10, delay_us],
                "zero_score_on_blank_and_double": True,
                "null_anytime_bound_5_correct_no_wrong": str(Fraction(1, 2**5)),
                "null_anytime_bound_7_correct_no_wrong": str(Fraction(1, 2**7)),
                "hypothetical_correct_probability_per_herald": design_hit,
                "iid_heralds_for_95pct_at_least_5_correct": hi,
                "mean_attempts_to_collect_that_many_if_p1_stays_1e_minus_4": int(hi / p1_example),
                "new_challenge_trials_analyzed": 0}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    raw = (json.dumps(compute(), indent=2, allow_nan=False) + "\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if check:
        if path.read_bytes() != raw:
            raise SystemExit("2360 independent result mismatch")
    else:
        with path.open("xb") as file:
            file.write(raw)
    print("2360 independent", sha256(raw).hexdigest()[:12])
