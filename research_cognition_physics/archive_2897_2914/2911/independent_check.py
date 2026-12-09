"""Independent flux-root, anomaly-character and calibrated phase-contrast audit."""

import argparse
import cmath
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZERO = (0,) * 6
PAIRS = tuple(itertools.combinations(range(4), 2))


def wedge(x, y):
    total = 0
    for i, pair in enumerate(PAIRS):
        for j, other in enumerate(PAIRS):
            perm = pair + other
            if len(set(perm)) == 4:
                inversions = sum(a > b for a, b in itertools.combinations(perm, 2))
                total += (-1) ** inversions * x[i] * y[j]
    return total


def fluxes(k, m):
    # Basis in order 12,13,14,23,24,34. The first two-torus is held fixed.
    return ((-1, 0, 0, 0, 0, m - k), (0, 0, 0, 0, 0, -m), ZERO)


def measure(roots):
    line = tuple(-sum(column) for column in zip(*roots))
    k = F(wedge(line, line), 2)
    m = sum(wedge(x, y) for x, y in itertools.combinations(roots, 2))
    traceless = [tuple(xi + F(li, 3) for xi, li in zip(x, line)) for x in roots]
    qc = sum(F(wedge(x, x), 2) for x in traceless)
    d = sum(F(wedge(x, x), 2) for x in roots)
    up_roots = [tuple(xi + li for xi, li in zip(x, line)) for x in roots]
    u = sum(F(wedge(x, x), 2) for x in up_roots)
    assert qc == 2 * k / 3 - m and (d, u) == (qc + k / 3, qc + 4 * k / 3)
    assert all(z.denominator == 1 for z in (k, d, u))
    return k, m, qc, d, u


def amplitude(qc, k, theta, phi):
    return cmath.exp(1j * (float(qc) * theta + float(k) * phi))


def quadratures(response, visibility, nuisance):
    signal = visibility * cmath.exp(1j * nuisance) * response
    return [(1 + signal.real) / 2, (1 + signal.imag) / 2]


def calibrated_unit(receipts, nuisance):
    signal = complex(2 * receipts[0] - 1, 2 * receipts[1] - 1)
    return signal / abs(signal) * cmath.exp(-1j * nuisance)


def cartesian(z):
    return [z.real, z.imag]


def experiment():
    old = json.loads((HERE.parent / "2904" / "results.json").read_text(encoding="utf-8"))
    assert old["orders_to_allowed_flux_at_receipts"] == {
        "1": [], "2": [], "3": [], "6": [1]}
    assert old["uniform_branch"]["signed_index"] == 1
    # All cases realized by split bundles, without an SU(3) clutching construction.
    for k, m in itertools.product(range(-6, 7), repeat=2):
        roots = fluxes(k, m)
        assert tuple(x[0] for x in roots) == (-1, 0, 0)
        assert measure(roots)[:2] == (k, m)
    # Mixed flux planes catch orientation or trace subtraction mistakes.
    mixed_tests = 0
    for shift in range(6):
        for sign in (-1, 1):
            roots = tuple(tuple(((j + 1) * (i + 1 + shift) % 7 - 3)
                                * sign ** (i + j) for i in range(6)) for j in range(3))
            measure(roots)
            mixed_tests += 1
    sectors = {name: measure(fluxes(*km)) for name, km in
               {"static": (0, 0), "A": (0, -1), "B": (1, 0), "H": (-1, -2)}.items()}
    theta, phi = .43, -.27
    unit = {name: amplitude(s[2], s[0], theta, phi) for name, s in sectors.items()}
    candidates = []
    for a, b in itertools.product(range(-4, 5), range(-9, 10)):
        # Prospective theta shift a turns and phi shift b thirds of a turn.
        is_period = all((s[2] * a + s[0] * F(b, 3)).denominator == 1
                        for s in sectors.values())
        assert is_period == ((b + 2 * a) % 3 == 0)
        if is_period and a == 1 and abs(b) <= 2:
            candidates.append([a, str(F(b, 3))])
    # Effective pair produced by down/up/electron mass phases in this convention.
    phases = (.19, -.23, .37)  # d,u,e
    eff_theta = theta + phases[0] + phases[1]
    eff_phi = phi + (phases[0] + 4 * phases[1]) / 3 + phases[2]
    for k, _, qc, d, u in sectors.values():
        full = amplitude(qc, k, theta, phi) * cmath.exp(
            1j * float(d * phases[0] + u * phases[1] + k * phases[2]))
        assert abs(full - amplitude(qc, k, eff_theta, eff_phi)) < 2e-14
    # Prediction uses two pairs of synthetic calibration receipts only. Background
    # phases are deliberately non-additive and independently registered.
    offsets = {"A": .21, "B": -.32, "H": .49}
    vis = {"A": .72, "B": .65}
    cals = {n: quadratures(unit[n], vis[n], offsets[n]) for n in ("A", "B")}
    a, b = (calibrated_unit(cals[n], offsets[n]) for n in ("A", "B"))
    prediction = a * a * b.conjugate()
    error = abs(cmath.phase(prediction * unit["H"].conjugate()))
    assert error < 2e-14
    raw_prediction_error = 2 * offsets["A"] - offsets["B"] - offsets["H"]
    assert abs(raw_prediction_error) > .03
    # Basis phase budget .01 per column -> twice first plus second gives .03.
    eps = .01
    max_phase_error = max(abs(cmath.phase((a * cmath.exp(1j * x)) ** 2 *
                          (b * cmath.exp(1j * y)).conjugate() / prediction))
                          for x, y in itertools.product((-eps, 0, eps), repeat=2))
    assert abs(max_phase_error - .03) < 1e-13
    for n in sectors:
        assert quadratures(unit[n], 0, offsets.get(n, 0)) == [.5, .5]
    return {
        "quantities_order": ["K", "m", "Qc", "down_index", "up_index"],
        "sector_rationals": {n: [str(q) for q in s] for n, s in sectors.items()},
        "unit_old_slice_plus_static_weight": [1, cartesian(unit["static"])],
        "all_integer_K_m_split_bundle_construction_examples_checked": 169,
        "other_mixed_flux_tests": mixed_tests,
        "one_colour_turn_compatible_partner_turns_in_test_window": candidates,
        "full_effective_angle_rephasing_example": [eff_theta, eff_phi],
        "basis_calibrated_probabilities_with_independent_backgrounds": cals,
        "heldout_phase_prediction_radians": cmath.phase(prediction),
        "heldout_direction_predicted": cartesian(prediction),
        "heldout_prediction_abs_phase_error": round(error, 13),
        "heldout_phase_radius_from_two_inputs": round(max_phase_error, 12),
        "unremoved_background_causes_error_radians": round(raw_prediction_error, 12),
        "which_path_orthogonal_two_receipts": [.5, .5],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = HERE / "independent_results.json"
    result = experiment()
    serial = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("2911 independent audit OK")
    else:
        target.write_text(serial, encoding="utf-8")
