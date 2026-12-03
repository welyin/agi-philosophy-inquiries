"""Finite calibration challenge for an endpoint sideband, conditional on its event count."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def log_no_control(science, controls, high):
    # Conditional hypergeometric zero in the control sample. Stable even for huge N.
    return -sum(math.log1p(controls/(science-i)) for i in range(high))


def minimum_controls(science, high, alpha):
    lo, hi = 0, science
    while log_no_control(science, hi, high) > math.log(alpha):
        hi *= 2
    while hi-lo > 1:
        mid = (lo+hi)//2
        if log_no_control(science, mid, high) <= math.log(alpha):
            hi = mid
        else:
            lo = mid
    assert log_no_control(science, hi-1, high) > math.log(alpha)
    return hi


def calculate():
    science, high = 200_000_000, 80   # Printed approximate size, not an exact experimental denominator.
    # Match the direct elementary combinatorial count in a small independent problem.
    assert math.isclose(math.exp(log_no_control(20,7,4)), math.comb(20,4)/math.comb(27,4))
    rows = []
    for alpha in (.10, .05, .01):
        n = minimum_controls(science, high, alpha)
        rows.append({"alpha":alpha, "zero_tail_controls":n,
                     "at_boundary_probability":round(math.exp(log_no_control(science,n,high)),12)})
    # Even marked heterogeneity in the unknown rate is harmless under matched stratification.
    n=rows[1]["zero_tail_controls"]
    counts=[(science//2,math.ceil(n/2),j) for j in (10,70)]
    exact = sum(log_no_control(s,c,k) for s,c,k in counts)
    upper = -sum(k*math.log1p(c/s) for s,c,k in counts)
    assert exact <= upper
    return {"nominal_science_records":science,"sideband_records":high,
            "zero_controls_by_design":rows,
            "matched_two_stratum_example":round(math.exp(exact),12),
            "max_at_100k_zero_controls":round(math.exp(log_no_control(science,100000,high)),9)}


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args=cli.parse_args()
    raw=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if raw != path.read_bytes():
            raise SystemExit("2368 independent result mismatch")
    else:
        with path.open("xb") as f:
            f.write(raw)
    print("2368 independent",hashlib.sha256(raw).hexdigest()[:12])
