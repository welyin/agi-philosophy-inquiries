"""Rational polynomial enclosures of the two signs used in the IVT argument."""
import argparse
from fractions import Fraction as F
from math import factorial
from pathlib import Path
import json

import numpy as np


Q = 10**14
OPS = np.array([F(1,10), F(-1,20), F(1,100)])


def rounded_matrix(a):
    return np.array([[F(round(Q*x), Q) for x in row] for row in a])


def sin_bounds(x):
    terms = [(-1)**i*x**(2*i+1)/factorial(2*i+1) for i in range(10)]
    return sum(terms), sum(terms[:-1])


def validate_constants():
    l, theta = F("1.18741041172"), F("0.77024879623")
    a, b = F("2.30940107676"), F("1.29099444874")
    eps = F(1,10**10)
    for value, squared in ((a,F(16,3)),(b,F(5,3))):
        assert (value-eps)**2 < squared < (value+eps)**2
    # The elementary 3.14159265358 < pi < 3.14159265360 bracket suffices.
    assert 7*(l-eps)**2 < F("3.14159265358")**2 < F("3.14159265360")**2 < 7*(l+eps)**2
    transfer = F(320,441)
    desired = F(2,3)/(4*transfer*(1-transfer))
    assert sin_bounds(3*(theta-eps)/2)[1]**2 < desired < sin_bounds(3*(theta+eps)/2)[0]**2
    return np.array([[0,a,0],[a,0,b],[0,b,0]], dtype=object), [l,theta,l]


def estimate(gamma):
    D, lengths = validate_constants()
    Z = np.diag([F(-2),F(-1),F(1)])
    re = np.diag([F(1), F(0), F(0)])
    im = re*0
    score = F(0)
    for H, length in zip([D,Z,D], lengths):
        h = length/12
        for _ in range(12):
            term_r, term_i = re.copy(), im.copy()
            new_r, new_i = term_r.copy(), term_i.copy()
            integral = OPS @ np.diag(term_r)
            for k in range(1,19):
                term_r, term_i = ((-gamma*term_r + H@term_i-term_i@H)*h/k,
                                  (-gamma*term_i - H@term_r+term_r@H)*h/k)
                new_r += term_r
                new_i += term_i
                integral += (OPS @ np.diag(term_r))/(k+1)
            score += F(round(Q*gamma*h*integral), Q)
            re, im = rounded_matrix(new_r), rounded_matrix(new_i)
    return score + OPS @ np.diag(re)


def calculate():
    # See proof for propagation with contractions; 2e-7 is a loose outward radius.
    radius = F(2,10**7)
    out = {}
    for gamma in (2,3):
        w = estimate(gamma)
        if gamma == 2:
            assert w + radius < F(1,25)
        else:
            assert w - radius > F(1,25)
        out[str(gamma)] = {"rational_center": str(w), "rigorous_absolute_radius": str(radius)}
    return {"round":2358, "W_enclosures":out}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    out = Path(__file__).with_name("sign_results.json")
    raw = (json.dumps(calculate(), indent=2)+"\n").encode()
    if parser.parse_args().check:
        if raw != out.read_bytes():
            raise SystemExit("2358 rational sign mismatch")
    else:
        with out.open("xb") as f:
            f.write(raw)
    print("2358 rational brackets verified")
