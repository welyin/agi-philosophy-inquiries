"""First passage versus instantaneous output population on the actual matched half-line."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


def bessel(n, x):
    # Only used for 0 <= x < 9. The convergent power series has a decreasing tail.
    term = (x/2)**n/math.factorial(n)
    terms = [term]
    for k in range(1, 100):
        term *= -x*x/(4*k*(n+k))
        terms.append(term)
        if abs(term) < 1e-18:
            return math.fsum(terms)
    raise ArithmeticError("Bessel series did not converge")


def root(n, left, right):
    initial = math.copysign(1., bessel(n, left))
    assert initial*bessel(n, right) < 0
    for _ in range(65):
        center = (left+right)/2
        if initial*bessel(n, center) > 0:
            left = center
        else:
            right = center
    return (left+right)/2


def radiated_population(t):
    return 1-sum((bessel(n, 2*t)+bessel(n+2, 2*t))**2 for n in range(4))


def exact_population_bounds(t):
    # Alternating series bounds at rational time. After term 30 the term moduli decrease.
    partial, errors = [], []
    for n in range(6):
        term = t**n / math.factorial(n)
        total = term
        for k in range(1, 31):
            term *= -t*t / (k*(n+k))
            total += term
        partial.append(total)
        errors.append(abs(term*t*t / (31*(n+31))))
    # For amplitude a with |a-a0|<=d, the squared error is at most d(2|a0|+d).
    center, radius = Fraction(1), Fraction(0)
    for n in range(4):
        a, d = partial[n]+partial[n+2], errors[n]+errors[n+2]
        center -= a*a
        radius += d*(2*abs(a)+d)
    return center-radius, center+radius


def finite_click(t, rate, length):
    # A sink at site 4; all three optical arms would carry identical couplings.
    h = np.diag(np.ones(length-1), 1)+np.diag(np.ones(length-1), -1)
    generator = -1j*h
    generator[4, 4] -= rate/2
    vals, modes = np.linalg.eig(generator)
    initial = np.eye(length)[:, 0]
    out = modes @ (np.exp(t*vals)*np.linalg.solve(modes, initial))
    return 1-np.vdot(out, out).real


def calculate():
    t1, t2 = root(4, 7.5, 7.7)/2, root(5, 8.7, 8.9)/2
    f1, f2 = radiated_population(t1), radiated_population(t2)
    middle = (t1+t2)/2
    b = [bessel(n, 2*middle)+bessel(n+2, 2*middle) for n in (3,4)]
    step = 1e-5
    assert np.isclose((radiated_population(middle+step)-radiated_population(middle-step))/(2*step),
                      2*b[0]*b[1], atol=1e-9)
    # A rational pair suffices even without knowing extremal Bessel zero positions.
    rational_drop = radiated_population(3.8)-radiated_population(4.38)
    lower = exact_population_bounds(Fraction(19, 5))[0]
    upper = exact_population_bounds(Fraction(219, 50))[1]
    assert lower-upper > Fraction(197, 10000)
    rate = 128
    numeric = finite_click(t1, rate, 40)
    assert np.isclose(numeric, finite_click(t1, rate, 50), atol=1e-11)
    assert 0 <= numeric <= 8*t1/rate < f1
    return {"round": 2359, "two_deadlines_gT": [round(t1, 10), round(t2, 10)],
            "instantaneous_halfline_population": [round(f1, 10), round(f2, 10)],
            "one_deadline_monotone_surrogate_error_lower": round((f1-f2)/2, 10),
            "drop_between_gT_3p80_and_4p38": round(rational_drop, 10),
            "local_irreversible_detector_kappa_over_g": rate,
            "true_click_upper_at_first_deadline": round(8*t1/rate, 10),
            "finite_50_site_model_click_at_first_deadline": round(float(numeric), 10)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    payload = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("2359 independent mismatch")
    else:
        with path.open("xb") as output:
            output.write(payload)
    print("2359 independent", hashlib.sha256(payload).hexdigest()[:12])
