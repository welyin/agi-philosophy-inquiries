"""Finite-baseline transverse shear bounds and a positive external source."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def interval(a, c, m, terms=24):
    z = a*c
    series = sum(z**j / (m*(j+1)+1) for j in range(terms))
    remainder = z**terms / ((m*(terms+1)+1)*(1-z))
    return a-(1-a*a)*c*(series+remainder), a-(1-a*a)*c*series


def root_bracket(m, radius, eta):
    c = radius**m
    lo, hi = 0., 1.
    for _ in range(55):
        a = (lo+hi)/2
        if interval(a, float(c), m)[0] < float(eta):
            lo = a
        else:
            hi = a
    a = (lo+hi)/2
    left, right = F(math.floor(a*1e11)-1,10**11), F(math.ceil(a*1e11)+1,10**11)
    assert interval(left,c,m)[1] < eta < interval(right,c,m)[0]
    return a, [str(left),str(right)]


def calculate():
    r, rows = F(1,2), []
    x, w = np.polynomial.legendre.leggauss(64)
    for q in (1,2,3):
        m = 2*q
        for eta in (F(0),F(1,1000)):
            a, certificate = root_bracket(m,r,eta)
            def shear(z):
                return (a-z**m)/(1-a*z**m)
            for j in range(q):
                direction = np.exp(1j*np.pi*j/q)
                chord = np.dot(w,shear(float(r)*x*direction))/2
                assert abs(chord-float(eta)) < 2e-14
            # Absorption-free empty core; positive material annulus carries the harmonic field.
            s = 1.125
            assert a*s**m < 1
            sigma2 = -2*a*s*s
            def coefficient(j):
                return 2*(1-a*a)*a**(j-1)*s**(m*j+2)/(m*j+1)
            coeff = [coefficient(j) for j in range(1,17)]
            tail = coefficient(17)/(1-a*s**m)
            reservoir = abs(sigma2)+sum(coeff)+tail
            angles = np.arange(1024)*2*np.pi/1024
            modulation = sigma2*np.cos(2*angles)
            for j, amp in enumerate(coeff,1):
                modulation += amp*np.cos((m*j+2)*angles)
            assert min(reservoir-abs(modulation)) >= -1e-14
            z = .4+.3j
            # Hessian directly from the ring's logarithmic Green function.
            source = s*np.exp(1j*angles)
            ring = -np.mean((reservoir+modulation)/(z-source)**2)
            assert abs(ring-shear(z)) < 1e-13
            rows.append(dict(axes=q, fractional_null_tolerance=float(eta),
                max_hidden_center=round(a,12), rational_enclosure=certificate,
                baseline_radius=float(r), annulus_radius=s,
                sufficient_positive_annulus_mean=round(reservoir,12)))
    return dict(round=2460, model="unit-radius holomorphic shear bound=1; finite chords",
                registered_cases=rows,
                finite_pulse_example=dict(half_baseline=0.5, total_hessian_bound=2.0,
                      total_force_bound=.3, pulse_width=.001, detector_velocity_error=.0002,
                      past_finite_pulse_fraction=round(2*.3*.001/(6*.5),10),
                      detector_fraction=round(.0002/.5,10)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    file = Path(__file__).with_name("independent_results.json")
    raw = (json.dumps(result,indent=2)+"\n").encode()
    if args.check:
        assert result == json.loads(file.read_text(encoding="utf-8"))
    else:
        file.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
