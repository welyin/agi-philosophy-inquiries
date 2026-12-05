"""Inclusive opposite-charge readings on explicit fermionic sectors."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def sector(d, neutrons, protons):
    return [
        sum(1 << i for i in (*n, *(d + j for j in p)))
        for n in itertools.combinations(range(d), neutrons)
        for p in itertools.combinations(range(d), protons)
    ]


def transfer(initial, final, family, d):
    rows = {mask: row for row, mask in enumerate(final)}
    operator = np.zeros((len(final), len(initial)), dtype=complex)
    for j, mask in enumerate(initial):
        for site in range(d):
            if not mask & (1 << site):
                continue
            reduced = mask ^ (1 << site)
            fermion_sign = (-1) ** ((mask & ((1 << site) - 1)).bit_count())
            for target in range(d):
                pos = d + target
                if reduced & (1 << pos):
                    continue
                signed_create = (-1) ** ((reduced & ((1 << pos) - 1)).bit_count())
                operator[rows[reduced | (1 << pos)], j] += (
                    fermion_sign * signed_create * family[target, site]
                )
    return operator


def haar(rng, d):
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(a)
    return q * np.exp(1j * np.angle(np.diag(r)))


def pretty(x):
    if abs(x) < 5e-13:
        return 0.0
    return round(float(x), 10)


def as_list(a):
    return [pretty(x) for x in a]


def run(cfg):
    rng = np.random.default_rng(cfg["seed"])
    d = cfg["orbitals_per_species"]
    n, p = cfg["parent_neutrons"], cfg["parent_protons"]
    mom, low, high = sector(d, n, p), sector(d, n - 1, p + 1), sector(d, n + 1, p - 1)
    wn, wp = haar(rng, d), haar(rng, d)
    arms = [
        wp @ np.diag(a) @ wn.conj().T
        for a in ([1, 2 ** -0.5, 0], [0, 2 ** -0.5, 1])
    ]
    forward = [transfer(mom, low, f, d) for f in arms]
    reverse = [transfer(high, mom, f, d).conj().T for f in arms]
    grams = [a.conj().T @ a - b.conj().T @ b for a, b in zip(forward, reverse)]
    err = np.linalg.norm(sum(grams) - (n - p) * np.eye(len(mom)), 2)
    assert err < 1e-12
    arm_extrema = [np.linalg.eigvalsh(g)[[0, -1]] for g in grams]
    assert all(np.ptp(e) > 1 for e in arm_extrema)

    # New daughter spectrometers and an unobserved old partner on each trial.
    deviations = []
    for _ in range(24):
        joint = rng.normal(size=(len(mom), 4)) + 1j * rng.normal(size=(len(mom), 4))
        joint /= np.linalg.norm(joint)
        spectra = []
        for fam, dim in [(forward, len(low)), (reverse, len(high))]:
            final_basis = haar(rng, dim)
            spectra.append(sum(np.linalg.norm(final_basis @ op @ joint) ** 2 for op in fam))
        deviations.append(abs(spectra[0] - spectra[1] - (n - p)))
    assert max(deviations) < 1e-12

    # One nucleon per site. site flips commute at different sites.
    flip = np.array([[0, 0], [1, 0]], complex)
    site_flips = []
    for j in range(3):
        factors = [flip if i == j else np.eye(2) for i in range(3)]
        site_flips.append(np.kron(np.kron(factors[0], factors[1]), factors[2]))
    qphase = np.array([1, 1j, 1])
    lower = sum(c * a for c, a in zip(qphase, site_flips))
    wrong_raise = sum(c * a.conj().T for c, a in zip(qphase, site_flips))
    state = np.zeros(8, complex)
    state[[2, 4]] = np.array([1, 1j]) / np.sqrt(2)
    entry = [np.linalg.norm(a @ state) ** 2 for a in [lower, lower.conj().T, wrong_raise]]
    assert np.allclose(entry, [1, 0, 2])

    # Independently recorded daughter energies; the coupling is omitted from the
    # commutator second moment, which can be calibrated without weak rates.
    amplitude2 = cfg["weak_amplitude_squared"]
    pulse_time = 0.08
    pulse_differences = []
    pulse_budgets = []
    for family in [forward, reverse]:
        observed, budget = 0., 0.
        for op in family:
            rows, cols = op.shape
            hamiltonian = np.zeros((cols+rows, cols+rows), dtype=complex)
            hamiltonian[cols:, :cols] = np.sqrt(amplitude2) * op
            hamiltonian[:cols, cols:] = np.sqrt(amplitude2) * op.conj().T
            eigs, basis = np.linalg.eigh(hamiltonian)
            gate = (basis*np.exp(-1j*pulse_time*eigs)) @ basis.conj().T
            ticks = np.linalg.norm(gate[cols:,:cols] @ joint)**2
            observed += ticks / pulse_time**2
            budget += pulse_time**2*amplitude2**2*np.linalg.norm(op,2)**4/3
        pulse_differences.append(observed)
        pulse_budgets.append(budget)
    pulse_diff = pulse_differences[0]-pulse_differences[1]
    assert abs(pulse_diff-amplitude2)<sum(pulse_budgets)
    cutoff, gap = cfg["visible_window_mev"], cfg["daughter_high_gap_mev"]
    spectrum = []
    for hidden, true_s in zip(cfg["one_neutron_dark_weights"], [0.25, 1.0]):
        high_state = np.array([np.sqrt(hidden), np.sqrt(1 - hidden)])
        daughter_h = gap * np.outer(high_state, high_state)
        energy, axes = np.linalg.eigh(daughter_h)
        produced = np.array([1., 0.])
        strengths = true_s * np.abs(axes.T @ produced)**2
        spectrum.append([true_s, strengths[energy <= cutoff].sum(),
                         strengths[energy > cutoff].sum()])
    assert np.isclose(spectrum[0][1], spectrum[1][1])
    tail = 0.16
    high_state = np.array([np.sqrt(tail), np.sqrt(1-tail)])
    daughter_h = gap * np.outer(high_state, high_state)
    energy, axes = np.linalg.eigh(daughter_h)
    current_on_parent = np.array([1., 0.])
    hits = amplitude2 * np.abs(axes.T @ current_on_parent)**2
    visible = hits[energy <= cutoff].sum()
    b_minus = np.linalg.norm(daughter_h @ current_on_parent)**2 / cutoff**2
    bracket = [visible, visible / (1 - b_minus)]
    assert bracket[0] < amplitude2 < bracket[1]
    return {
        "round": 2772,
        "parent_sector_dimension": len(mom),
        "one_aperture_gain_extrema": [as_list(e) for e in arm_extrema],
        "two_aperture_operator_error": pretty(err),
        "old_partner_and_daughter_basis_trials": len(deviations),
        "max_sum_error": pretty(max(deviations)),
        "same_q_example_forward_reverse_adjoint_reverse_wrong": as_list(entry),
        "finite_pulse_time_and_two_direction_gain": as_list([pulse_time,pulse_diff]),
        "finite_pulse_absolute_error_budget": pretty(sum(pulse_budgets)),
        "indistinguishable_window_true_gain_visible_hidden": [as_list(a) for a in spectrum],
        "finite_window_mev": cutoff,
        "high_daughter_mev": gap,
        "normalized_second_moment_over_cut_squared": pretty(b_minus),
        "finite_window_visible_gain": pretty(visible),
        "certified_gain_interval": as_list(bracket),
        "actual_gain_for_test": amplitude2,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8-sig")))
    data = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path = ROOT / "results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("saved results differ")
    else:
        path.write_bytes(data)
    print("2772", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
