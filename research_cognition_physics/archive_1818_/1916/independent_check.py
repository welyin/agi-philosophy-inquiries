"""Exact finite-box radiative thresholds and an explicit soft recoil sequence."""

import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path


def norm2(vector):
    return sum(x*x for x in vector)


def radical(integer):
    for coefficient in reversed(range(1, math.isqrt(integer)+1)):
        if integer % (coefficient**2) == 0:
            return integer//coefficient**2, coefficient


def original_box():
    # The photon has energy < 2.49, both fermions have |p| < 3.4.
    particles = [p for p in itertools.product(range(-3, 4), repeat=3) if norm2(p) <= 11]
    photons = [k for k in itertools.product(range(-2, 3), repeat=3) if 0 < norm2(k) <= 6]
    tested, solutions = 0, 0
    for k in photons:
        for p in particles:
            q = tuple(-x-y for x, y in zip(k, p))
            if norm2(q) > 11:
                continue
            tested += 1
            terms = [radical(norm2(k)), radical(9+norm2(p)), radical(9+norm2(q))]
            if all(base == 2 for base, _ in terms) and sum(a for _, a in terms) == 6:
                solutions += 1
    assert tested > 0 and solutions == 0
    return {"recoil_candidates_checked": tested, "radiative_solutions": solutions}


def recoil(n):
    length_multiple = 36*n*n
    z = 3-F(1, n)
    t = (9-z*z)/6
    photon = (t, t, 0)
    plus, minus = ((-t/2, -t/2, sign*z) for sign in (1, -1))
    coefficient = (6-t)/2  # fermion energy = sqrt(2) times coefficient
    for p in (plus, minus):
        assert 9+norm2(p) == 2*coefficient**2
        assert all((F(x)*length_multiple/3).denominator == 1 for x in p)
        assert 1+norm2([x/3 for x in p]) == 2*(coefficient/3)**2
    assert all((F(x)*length_multiple).denominator == 1 for x in photon)
    assert all(k+a+b == 0 for k, a, b in zip(photon, plus, minus))
    assert t + 2*coefficient == 6
    return {"step": n, "box_length_over_original": length_multiple,
            "photon_energy_over_total": str(t/6), "outgoing_axial_momentum": str(z),
            "pair_mass_shell_and_six_light_legs_exact": True}


def soft_support():
    rows = []
    energy, momentum = 3*math.sqrt(2), 3
    for cosine in (0., 0.5, 0.8):
        transverse = math.sqrt(1-cosine*cosine)
        den = [energy-s*momentum*cosine for s in (-1, 1)]
        em = sum(momentum*transverse/d for d in den)
        gravity = sum((momentum*transverse)**2/d for d in den)
        light_gravity = 3*sum((momentum*transverse/3)**2/(d/3) for d in den)
        assert math.isclose(light_gravity, gravity)
        assert math.isclose(gravity/(em*transverse), momentum)
        rows.append([cosine, round(em, 10), round(gravity, 10)])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    data = {"original_three_excitation_box": original_box(),
            "matched_recoil_sequence": [recoil(n) for n in (1, 2, 8, 64)],
            "born_legs_angle_cos_em_gravity": soft_support()}
    wire = json.dumps(data, indent=2) + "\n"
    output = Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        assert json.loads(output.read_text(encoding="utf8")) == data
    else:
        output.write_text(wire, encoding="utf8")
    print("1916 independent", hashlib.sha256(wire.encode()).hexdigest()[:12])
