"""Translation/rotation identifiability for four independently addressable patches."""

import argparse
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path


SIGNS = (-1, 1)
DEST = Path(__file__).with_name("independent_results.json")


def interval(r, t):
    return -1 + abs(r + t), 1 - abs(r - t)


def cells(r, t, f):
    # R is the patch address, T is minus the angular-impulse sign.
    return {(R, T): (1 + R*r + T*t + R*T*f)/4 for R in SIGNS for T in SIGNS}


def check():
    cases = 0
    for r in [F(k, 10) for k in range(-10, 11)]:
        for t in [F(k, 10) for k in range(-10, 11)]:
            low, high = interval(r, t)
            for f in (low, (low+high)/2, high):
                mass = cells(r, t, f)
                assert min(mass.values()) >= 0 and sum(mass.values()) == 1
                assert sum(R*p for (R,T), p in mass.items()) == r
                assert sum(T*p for (R,T), p in mass.items()) == t
                assert sum(R*T*p for (R,T), p in mass.items()) == f
            for f in (low-F(1,100), high+F(1,100)):
                assert min(cells(r,t,f).values()) < 0
            cases += 1

    r, t = F(1,5), F(3,5)
    lo, hi = interval(r,t)
    examples = []
    for f in (lo, hi):
        mass = cells(r,t,f)
        examples.append({f"R={R},s={s}": float(mass[R,R*s])
                         for R in SIGNS for s in SIGNS})
    dr, dt, nonabsorptive = F(1,50), F(1,25), F(1,50)
    # The last interval is conservative: one parasitic channel can affect
    # both measured torque and net force; do not claim simultaneous sharpness.
    safe = [-1 + max(0,abs(r+t)-dr-dt) - 2*nonabsorptive,
            1 - max(0,abs(r-t)-dr-dt) + 2*nonabsorptive]
    for f in (lo, hi):
        i0 = sum(-R*s*cells(r,t,f)[R,R*s] for R in SIGNS for s in SIGNS)
        i1 = sum(-(R-F(4,3))*s*cells(r,t,f)[R,R*s] for R in SIGNS for s in SIGNS)
        assert (i1-i0)/F(4,3) == f
    return {
        "round":2512, "r_t_grid_cases":cases,
        "registered_patch_half_asymmetry":float(r),
        "registered_minus_angular_impulse_over_aE_c":float(t),
        "sharp_example_force_impulse_c_over_E":[float(lo),float(hi)],
        "attainers_in_original_patch_and_beam_direction":examples,
        "conservative_interval_with_read_errors_and_scatter":[float(x) for x in safe],
        "independent_two_pivot_example_lever_m":0.04,
        "conditional_torque_error_each_fNm":0.1,
        "conditional_force_error_fN":2*0.1/0.04,
        "optical_countermodels_and_error_examples_are_synthetic":True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload=(json.dumps(check(),indent=2,sort_keys=True)+"\n").encode()
    if args.check:
        if json.loads(DEST.read_bytes()) != json.loads(payload):
            raise SystemExit("2512 independent results mismatch")
    else:
        DEST.write_bytes(payload)
    print("2512 independent", hashlib.sha256(payload).hexdigest()[:12])
