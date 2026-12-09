"""LO singlet spin-two evolution, physical contractions, two independent collider inputs."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
N_F = 5
BETA = 11 - 2*N_F/3
A = 4 * (4/3) / 3
B = N_F/3
EXPONENT = 2*(A+B)/BETA
PI = np.array([B, A])/(A+B)


def alpha_run(alpha, source, destination):
    return 1 / (1/alpha + BETA/(2*math.pi) * math.log(destination/source))


def high_to_low_coefficients(high, factor):
    mean = PI @ high
    difference = high[0] - high[1]
    return mean + factor*difference*np.array([PI[1], -PI[0]])


def allowed_quark(quark, gluon):
    return [max(quark[0]-quark[1], 1-gluon[0]-gluon[1]),
            min(quark[0]+quark[1], 1-gluon[0]+gluon[1])]


def calculate():
    # OPAL arXiv:1101.1470 Table 7; JADE arXiv:0810.1389 Table 5.
    high, low = 91.3, 35.0
    opal, opal_err = 0.1196, 0.0040
    jade, jade_errors = 0.1412, [0.0009, 0.0032, 0.0049, 0.0047]
    jade_err = math.sqrt(sum(x*x for x in jade_errors))
    predicted_jade = alpha_run(opal, high, low)
    r = (opal/predicted_jade)**EXPONENT
    assert 0 < r < 1
    low_coeff = high_to_low_coefficients(np.array([1., 0.]), r)
    input_moments = [np.array([x, 1-x]) for x in [0.6, 0.4]]
    paired = []
    for mom in input_moments:
        high_mom = PI + r*(mom-PI)
        low_contraction = low_coeff @ mom
        assert np.isclose(low_contraction, high_mom[0])
        paired.append([mom.tolist(), high_mom.tolist(), low_contraction])
    # Independent RK4 of all three flows. Start at high scale to check the sign.
    p = np.array([[-A, B], [A, -B]])
    assert np.allclose(p.sum(axis=0), 0) and np.allclose(p @ PI, 0)
    def deriv(y):
        alpha = y[0]
        return np.r_[-BETA*alpha**2/(4*math.pi),
                     alpha/(2*math.pi) * (p @ y[1:3]),
                     -alpha/(2*math.pi) * (p.T @ y[3:5])]
    y = np.r_[opal, paired[0][1], 1., 0.]
    dt = 2*math.log(low/high)/64
    for _ in range(64):
        h1 = deriv(y)
        h2 = deriv(y + dt*h1/2)
        h3 = deriv(y + dt*h2/2)
        h4 = deriv(y + dt*h3)
        y += dt*(h1+2*h2+2*h3+h4)/6
    assert np.allclose(y, np.r_[predicted_jade, input_moments[0], low_coeff], atol=5e-12, rtol=0)
    pion = allowed_quark((.575,.079),(.402,.053))
    kaon = allowed_quark((.683,.050),(.422,.067))
    assert max(pion[0],kaon[0]) <= .64 <= min(pion[1],kaon[1])
    return {
        "fixed_active_qcd_flavors": N_F, "power": EXPONENT, "quark_gluon_stationary_fractions": PI.tolist(),
        "OPAL91p3_input": [opal,opal_err],
        "JADE35_with_quadrature_width": [jade,jade_err],
        "OPAL_only_alpha35_one_loop_prediction": predicted_jade,
        "ratio_Wilson_difference_35_over_91p3_OPAL_only": r,
        "ratio_from_two_actual_alpha_central_values_LL": (opal/jade)**EXPONENT,
        "two_endpoint_width_rectangle_ratio":
            [f([(x/y)**EXPONENT for x,y in itertools.product([opal-opal_err,opal+opal_err],
                                                             [jade-jade_err,jade+jade_err])]) for f in (min,max)],
        "design_unit_quark_source_at_high_coefficients_low": low_coeff.tolist(),
        "design_low_high_quark_gluon_moments_and_invariant_response": paired,
        "lattice_2GeV_quark_fraction_conditional_boxes_pion_kaon": [pion,kaon],
        "lattice_K_minus_pi_quark_fraction_box": [kaon[0]-pion[1],kaon[1]-pion[0]],
        "lattice_allowed_equal_quark_fraction_example": .64
    }


def rounded(x):
    if isinstance(x, dict):
        return {key: rounded(val) for key, val in x.items()}
    if isinstance(x, list):
        return [rounded(y) for y in x]
    return float(f"{x:.11g}") if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    value = rounded(calculate())
    destination = HERE / "independent_results.json"
    if args.check:
        assert json.loads(destination.read_text(encoding="utf-8")) == value
        print("3109 independent: QCD window, RK4 dual evolution, contractions and hadron boxes verified")
    else:
        destination.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
