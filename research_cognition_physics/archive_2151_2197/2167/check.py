"""Finite nuclear current and certified partial integrals of two published central profiles."""
import argparse
from fractions import Fraction
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def exp_minus_partial(x, order):
    term = total = Fraction(1)
    for k in range(1, order + 1):
        term *= -x / k
        total += term
    return total


def printed_interval(value):
    digits = len(value.partition(".")[2])
    half = Fraction(1, 2 * 10**digits)
    return Fraction(value)-half, Fraction(value)+half


def certified_ball_bound(terms, count=64):
    # Lower integral on [0,3] for the entire last-digit rounding box.
    # Work in exact rationals, including rigorous odd/even Taylor enclosures of exp(-x).
    total = Fraction(0)
    step = Fraction(3, count)
    for i in range(count):
        lo, hi = i*step, (i+1)*step
        for power, (amplitude, width, centre) in enumerate(terms, start=3):
            coeff, _ = printed_interval(amplitude)
            smin, smax = printed_interval(width)
            cmin, cmax = printed_interval(centre)
            if coeff >= 0:
                distance = max(abs(lo-cmax), abs(hi-cmin))
                x = distance**2/(2*smin**2)
                value = coeff * lo**power * max(0, exp_minus_partial(x, 13))
            else:
                distance = max(0, cmin-hi, lo-cmax)
                x = distance**2/(2*smax**2)
                value = coeff * hi**power * exp_minus_partial(x, 14)
            total += step*value
    assert total > 0
    return int(4*Fraction(314159,100000)*total)  # round down; pi > 3.14159


def exp_lookup(max_index):
    """Certified bounds at multiples of 1/1024, stored as scaled integers."""
    scale = 10**14
    t = Fraction(1, 1024)
    lower_step = (scale*exp_minus_partial(t, 3)).__floor__()
    upper_step = (scale*exp_minus_partial(t, 2)).__ceil__()
    lower, upper = [scale], [scale]
    for _ in range(max_index):
        lower.append(lower[-1]*lower_step//scale)
        upper.append(-(-upper[-1]*upper_step//scale))
    return lower, upper, scale


def variation_floor(terms, count=3072):
    """Rigorous integral of |C| on [0,9], including rounding of every printed input."""
    terms = [[printed_interval(field) for field in row] for row in terms]
    low_exp, high_exp, scale = exp_lookup(40000)
    total = Fraction(0)
    step = Fraction(9, count)
    for i in range(count):
        left, right = i*step, (i+1)*step
        lo = hi = 0
        for power, (a, s, centre) in enumerate(terms, start=3):
            far = max(abs(left-centre[1]), abs(right-centre[0]))
            near = max(0, centre[0]-right, left-centre[1])
            index_hi = (512*far**2/s[0]**2).__ceil__()
            index_lo = (512*near**2/s[1]**2).__floor__()
            lo_shape = left**power * low_exp[index_hi] / scale
            hi_shape = right**power * high_exp[index_lo] / scale
            lo += a[0] * (lo_shape if a[0] >= 0 else hi_shape)
            hi += a[1] * (hi_shape if a[1] >= 0 else lo_shape)
        total += max(0, lo, -hi)*step
    return int(100*4*Fraction(314159,100000)*total)/100


def integrate(terms, q, step):
    radii = (np.arange(round(26/step)) + 0.5)*step
    curve = np.zeros_like(radii)
    for power, row in enumerate(terms, start=3):
        coeff, width, centre = map(float, row)
        curve += 4*np.pi*coeff*radii**power*np.exp(-0.5*((radii-centre)/width)**2)
    return np.array([curve.sum(), np.abs(curve).sum(),
                     curve[radii<3].sum(), (curve*np.sinc(q*radii/np.pi)).sum()])*step


def run():
    data = json.loads((HERE/"inputs.json").read_bytes())
    caps = {name:sqrt(6*n*p) for name,(n,p) in data["initial_neutrons_final_protons"].items()}
    angular_caps = {name:4*sqrt(n*p/3) for name,(n,p) in data["initial_neutrons_final_protons"].items()}
    output = {"one_body_reduced_bounds":{k:round(v, 8) for k,v in caps.items()},
              "spin_resolved_bounds":{k:round(v,8) for k,v in angular_caps.items()}, "profiles":{}}
    for name, terms in data["profiles"].items():
        fine = integrate(terms, data["probe_q_inv_fm"], 0.0001)
        coarse = integrate(terms, data["probe_q_inv_fm"], 0.00025)
        assert max(abs(fine-coarse)) < 0.0001
        integral, variation, ball, smooth = fine
        floor = certified_ball_bound(terms)
        assert floor < ball
        absolute_floor = variation_floor(terms)
        assert angular_caps["all_nucleons"] < absolute_floor < variation
        output["profiles"][name] = dict(net=round(integral,7), variation=round(variation,7),
            ball_3fm=round(ball,7), certified_ball_lower_including_table_rounding=floor,
            certified_variation_lower_including_table_rounding=absolute_floor,
            j0_moment=round(smooth,7), variation_over_spin_resolved_cap=round(variation/angular_caps["all_nucleons"],7))
    assert output["profiles"]["mDG"]["certified_ball_lower_including_table_rounding"] > caps["inert_56Ni_core"]
    assert output["profiles"]["mTG"]["certified_ball_lower_including_table_rounding"] > caps["all_nucleons"]
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("one-body composition, two rounded-profile bounds and smooth form factors verified")
    else:
        print(json.dumps(result, indent=2))
