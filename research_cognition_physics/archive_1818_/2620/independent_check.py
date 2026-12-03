"""Neutral vector sources, a flavour-tagged sea, and a one-defect recovery test."""

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path


SW2 = Fraction(231, 1000)  # Design value; the rank statement holds for every SW2.
HC = 0.1973269804          # GeV fm
ETA = 1 / 64
FILE = Path(__file__).with_name("independent_results.json")


def currents(flavour):
    u, d, s = flavour
    electromagnetic = (2 * u - d - s) / 3
    weak = u - d - s - 4 * SW2 * electromagnetic
    return electromagnetic, weak


def visible(electromagnetic, weak):
    difference = weak + 4 * SW2 * electromagnetic
    return 3 * electromagnetic - difference, 3 * electromagnetic - 2 * difference


def mirror_defect(proton, neutron):
    up, dp, sp = proton
    un, dn, sn = neutron
    return ((up - dn) + 2 * (un - dp) + sp - sn) / 3


def radius_amplitude(q_squared, r_squared):
    return math.exp(-q_squared * r_squared / (6 * HC**2))


def sea_form_factor(q_squared):
    return ETA * (radius_amplitude(q_squared, 0.49) - radius_amplitude(q_squared, 0.81))


def flavour_witness(q_squared, strange_is_narrow):
    # One of the two quarks has the narrow positive density. Both antiquarks are broad.
    valence = radius_amplitude(q_squared, 0.65)
    infill = sea_form_factor(q_squared)
    if strange_is_narrow:
        return (2 * valence, valence, infill)
    return (2 * valence, valence + infill, 0.0)


def exact_row_and_recovery_tests():
    tests = 0
    for numerator in range(-6, 7):
        proton = tuple(Fraction(x, 19) for x in (21, 11, numerator))
        neutron = tuple(Fraction(x, 23) for x in (13, 24, -numerator))
        xp, yp = currents(proton)
        xn, yn = currents(neutron)
        unpacked_u, unpacked_ds = visible(xp, yp)
        assert (unpacked_u, unpacked_ds) == (proton[0], proton[1] + proton[2])
        un, _ = visible(xn, yn)
        assert (1 - 4 * SW2) * xp - xn - yp == proton[2] - mirror_defect(proton, neutron)
        # Vary only the actual unbounded coordinate, then impose a real tolerance on d_p-u_n.
        center = unpacked_ds - un
        epsilon = Fraction(1, 100)
        for sign in (-1, 1):
            dp = un + sign * epsilon
            sp = unpacked_ds - dp
            assert currents((unpacked_u, dp, sp)) == (xp, yp)
            assert sp == center - sign * epsilon
        # A third signed row W with known unequal d and s weights gives s at each momentum.
        cu, cd, cs = (Fraction(x, 7) for x in (2, -1, 3))
        tagged = sum(c * v for c, v in zip((cu, cd, cs), proton))
        assert (tagged - cu * unpacked_u - cd * unpacked_ds) / (cs - cd) == proton[2]
        tests += 1
    return tests


def calculate():
    tests = exact_row_and_recovery_tests()
    for j in range(101):
        q2 = j / 100
        first = flavour_witness(q2, True)
        second = flavour_witness(q2, False)
        for x, y in zip(currents(first), currents(second)):
            assert abs(x - y) < 1e-14
    # Direct radius from the change in nonnegative normalised component densities.
    radius = ETA * (0.49 - 0.81)
    h = 1e-5
    forward_derivative = (-3 * sea_form_factor(0) + 4 * sea_form_factor(h) - sea_form_factor(2*h)) / (2*h)
    assert abs(-6 * HC**2 * forward_derivative - radius) < 2e-10
    source = "https://arxiv.org/abs/"
    return {
        "tree_vector_exact_rational_tests": tests,
        "identical_neutral_forms_on_grid_points": 101,
        "illustrative_same_currents": {
            "rare_pair_configuration_probability": ETA,
            "narrow_and_broad_mean_square_radii_fm2": [0.49, 0.81],
            "strange_radii_A_B_fm2": [round(radius, 9), 0],
            "strange_A_minus_B_by_Q2_GeV2": {str(q): round(sea_form_factor(q), 10)
                                               for q in (0.077, 0.100, 0.109)},
        },
        "independent_lattice_strange_radius_fm2": [
            {"source": source + "1606.07075", "value": -0.0043, "errors": [0.0016, 0.0014]},
            {"source": source + "1909.10744", "value": -0.0048, "reported_error": 0.0006},
        ],
        "real_HAPPEX": {"source": source + "nucl-ex/0609002",
                        "helium_Q2_GeV2": 0.077, "proton_Q2_GeV2": 0.109,
                        "He_asymmetry_ppm": [6.40, 0.23, 0.12],
                        "H_asymmetry_ppm": [-1.58, 0.12, 0.04]},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = (json.dumps(calculate(), indent=2, sort_keys=True) + "\n").encode("utf-8")
    if args.check:
        if FILE.read_bytes() != out:
            raise SystemExit("stored results differ")
    else:
        FILE.write_bytes(out)
    print(hashlib.sha256(out).hexdigest()[:12])


if __name__ == "__main__":
    main()
