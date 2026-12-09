"""Finite Wilson cycle: independent bulk-root check, finite gaps and partner port."""
import argparse
import cmath
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

OUT = Path(__file__).with_name("independent_results.json")


def spectrum(sites, phase):
    # Exact single-cargo local bonds, in units J=1.
    transport = np.roll(np.eye(sites, dtype=complex), 1, axis=0)
    transport[0, -1] = cmath.exp(1j * phase)
    laplacian = 2 * np.eye(sites) - transport - transport.conj().T
    levels = np.linalg.eigvalsh(laplacian)
    predicted = sorted(4 * math.sin((phase + math.tau * k) / (2 * sites)) ** 2
                       for k in range(sites))
    np.testing.assert_allclose(levels, predicted, atol=1e-12)
    return levels


def reconstruct_integer_condition():
    t = Fraction(1, 2)
    shell = []
    for left, right in itertools.combinations(range(5), 2):
        for sign in (-1, 1):
            shell.append([sign if left <= y < right else 0 for y in range(4)])
    rows = {}
    for s in range(1, 9):
        roots = [w for w in shell if (s * t * w[2]).denominator == 1]
        center_is_trivial = (s * t).denominator == 1
        assert len(roots) == (20 if center_is_trivial else 8)
        rows[str(s)] = [center_is_trivial, len(roots)]
    return rows


def calculate():
    sites = 7
    charges = [-2] * 3 + [3] * 2
    # gamma=(exp(2pi i/3), -1, exp(i pi/3)) in the product group
    for i, q in enumerate(charges):
        exponent = Fraction(1, 3) if i < 3 else Fraction(1, 2)
        assert (exponent + Fraction(q, 6)).denominator == 1
    holonomy = [0] * 3 + [math.pi] * 2
    ring_periodic, ring_cross = spectrum(sites, 0), spectrum(sites, math.pi)
    roots = {0: 0, 1: 0}
    for a in range(5):
        for b in range(5):
            if a != b:
                roots[int(abs(holonomy[a] - holonomy[b]) > 0)] += 1
    result = {"round": 3153, "cover_s__center_transparent_and_left_roots": reconstruct_integer_condition(),
              "sites": sites, "periodic_and_antiperiodic_root_counts": [roots[0], roots[1]],
              "upper_block_first_excited_and_cross_lowest_in_J": [round(float(x), 10) for x in (ring_periodic[1], ring_cross[0])],
              "heldout_gap_ratio_cross_to_calibration": round(float(ring_cross[0] / ring_periodic[1]), 10),
              "indistinguishable_on_adjoint": {}}
    for k in (0, 1):
        shift = math.tau * k / 5
        total = [phase + shift for phase in holonomy]
        w = np.diag(np.exp(1j * np.array(total)))
        assert abs(np.linalg.det(w) - 1) < 1e-12
        visibility = np.trace(w) / 5
        singlet = np.eye(5).ravel() / math.sqrt(5)
        independently = np.vdot(singlet, np.kron(w, np.eye(5)) @ singlet)
        np.testing.assert_allclose(independently, visibility)
        np.testing.assert_allclose(np.kron(w, w.conj()) @ singlet, singlet)
        color, weak = [max(0, spectrum(sites, phi)[0]) for phi in [total[0], total[-1]]]
        result["indistinguishable_on_adjoint"][str(k)] = {
            "defining_probe_color_and_weak_lowest_in_J": [round(float(e), 10) for e in (color, weak)],
            "one_arm_trace_visibility_Re_Im": [round(float(x), 10) for x in (visibility.real, visibility.imag)],
            "singlet_probability_one_leg_and_both": [0.04, 1.0]}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        assert json.loads(OUT.read_text(encoding="utf-8")) == result
        print("3153 independent check OK")
    else:
        OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

