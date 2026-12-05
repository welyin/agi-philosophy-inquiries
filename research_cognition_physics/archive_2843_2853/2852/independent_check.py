"""Reconstruct two filled-band CAR pump branches without importing the author's code."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MODE_COUNT = 12
LEVELS = MODE_COUNT + 1
MU, MD = .00216, .00467
P, EPS = .35, 1e-9


def occupations():
    # Each positive/negative level pair is occupied by exactly one fermion.
    # Order the two levels next to each other; a bilinear then crosses the
    # preceding occupied pairs twice. A fixed orbital phase absorbs its sign.
    count = np.zeros((LEVELS, LEVELS))
    for mask in range(1 << MODE_COUNT):
        j = mask.bit_count()
        for slot in range(MODE_COUNT):
            l = (mask ^ (1 << slot)).bit_count()
            count[l, j] += 1
    sizes = np.array([math.comb(MODE_COUNT, k) for k in range(LEVELS)])
    return count / np.sqrt(np.outer(sizes, sizes))


def physical_mode(mass, changed):
    energy = math.hypot(P, mass)
    beta = np.array([[0., 1.], [1., 0.]])
    for direction in [-1, 1]:
        for spin in [-1, 1]:
            h = np.array([[direction * spin * P, mass], [mass, -direction * spin * P]])
            energy_basis = np.linalg.eigh(h)[1]
            scalar = energy_basis.T @ (mass * beta) @ energy_basis
            np.testing.assert_allclose(np.diag(scalar), [-mass ** 2 / energy, mass ** 2 / energy])
            np.testing.assert_allclose(abs(scalar[0, 1]), mass * P / energy)
    scalar_all = np.diag(2 * np.arange(LEVELS) * mass ** 2 / energy)
    scalar_all += changed * mass * P / energy
    return energy, scalar_all


def flat(ku, kd, pump):
    return (ku * LEVELS + kd) * 2 + pump


def simulated(m_u, m_d, scalar_u, scalar_d, which, normal_order):
    eu, ed = [math.hypot(P, m) for m in (m_u, m_d)]
    m, e = (m_u, eu) if which == "u" else (m_d, ed)
    omega = 2 * e
    pump_orbital = np.array([[0., 1.], [1., 0.]])
    matter = np.kron(scalar_u, np.eye(LEVELS)) + np.kron(np.eye(LEVELS), scalar_d)
    if not normal_order:
        matter -= np.eye(LEVELS ** 2) * MODE_COUNT * (m_u ** 2 / eu + m_d ** 2 / ed)
    v = EPS * np.kron(matter, pump_orbital)
    bare = np.array([2 * eu * ku + 2 * ed * kd + omega * (w - 1)
                     for ku in range(LEVELS) for kd in range(LEVELS) for w in range(2)])
    generator = np.diag(bare) + v
    vac = flat(0, 0, 1)
    bright = flat(int(which == "u"), int(which == "d"), 0)
    pair_indices = [vac, bright]
    root = np.eye(len(bare))[:, pair_indices]
    ideal = v[np.ix_(pair_indices, pair_indices)]
    time = math.pi / (2 * abs(ideal[0, 1]))
    # Construct a dressed two-column intertwiner explicitly. Its residual
    # gives a unitary Duhamel bound independent of the numerical spectrum.
    outside = np.ones(len(bare), dtype=bool)
    outside[pair_indices] = False
    dressing = np.zeros_like(root)
    dressing[outside] = -v[outside][:, pair_indices] / bare[outside, None]
    residual = v @ dressing - dressing @ ideal
    comparison_bound = 2 * np.linalg.norm(dressing, 2) + time * np.linalg.norm(residual, 2)
    # Project the success port only after allowing all multipair occupations.
    values, basis = np.linalg.eigh(generator)
    final = basis @ (np.exp(-1j * values * time) * basis[vac, :])
    reverse = np.sum(basis[vac, :] * np.exp(-1j * values * time) * basis[bright, :])
    np.testing.assert_allclose(reverse, final[bright], atol=2e-14)
    probs = abs(final.reshape(LEVELS, LEVELS, 2)) ** 2
    accepted = probs[int(which == "u"), int(which == "d"), 0] / 4
    missed = sum(probs[ku, kd].sum() for ku in range(LEVELS) for kd in range(LEVELS)
                 if ku + kd >= 2)
    assert .24999 < accepted <= .25000000001
    assert comparison_bound < .00011
    np.testing.assert_allclose(probs.sum(), 1.0, atol=2e-13)
    # On the chosen actual orbital the triplet of color pairs has identical
    # amplitude. Any spectator may correlate with any tested input color.
    rng = np.random.default_rng(2852)
    incoming = rng.normal(size=(3, 3, 4)) + 1j * rng.normal(size=(3, 3, 4))
    incoming /= np.linalg.norm(incoming)
    row = reverse * np.eye(3, dtype=complex) / math.sqrt(12)
    contracted = np.tensordot(row, incoming, axes=([0, 1], [0, 1]))
    np.testing.assert_allclose(contracted, reverse * np.trace(incoming, axis1=0, axis2=1)
                               / math.sqrt(12), atol=1e-14)
    return {"dark_counts_assumed_zero": True, "time_s": time * 6.582119569e-25,
            "bright_population_numerical": float(abs(final[bright]) ** 2),
            "chosen_spin_momentum_probability_numerical": float(accepted),
            "bound_on_two_column_error": float(comparison_bound),
            "chosen_probability_certified_lower": float((1 - comparison_bound) ** 2 / 4),
            "all_multi_pair_population_numerical": float(missed),
            "known_colour_record_singlet_fidelity": 1 / 3}


def run():
    changed = occupations()
    eu, scalar_u = physical_mode(MU, changed)
    ed, scalar_d = physical_mode(MD, changed)
    return {"energy_gap_difference_GeV": 2 * (ed - eu), "per_flavour_modes": MODE_COUNT,
            "accessible_symmetric_matrix_dimension": 2 * LEVELS ** 2,
            "vacuum_counterbias_GeV": EPS * MODE_COUNT * (MU ** 2 / eu + MD ** 2 / ed),
            **{f"{case}_{flavor}": simulated(MU, MD, scalar_u, scalar_d, flavor, normalized)
               for case, normalized in [("normal_order", True), ("bare_control", False)]
               for flavor in ("u", "d")}}


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    else:
        np.testing.assert_allclose(a, b, rtol=2e-8, atol=3e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    row = run()
    path = HERE / "independent_results.json"
    if parser.parse_args().write:
        path.write_text(json.dumps(row, indent=2) + "\n", encoding="utf8")
    else:
        compare(row, json.loads(path.read_text(encoding="utf8")))
    print("2852 independent: Dirac doublets, finite pump, all occupations and reversible singlet contraction checked")
