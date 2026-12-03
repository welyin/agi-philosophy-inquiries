"""Finite, exactly energy-balanced single-mode test of the oriented birth contact."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def displacement(n, m, z):
    """Photon-number basis matrix element of exp(z a* - z* a)."""
    factorial = math.factorial
    terms = [
        z ** (n - k) * (-z.conjugate()) ** (m - k)
        / (factorial(n - k) * factorial(m - k) * factorial(k))
        for k in range(min(n, m) + 1)
    ]
    return math.exp(-abs(z) ** 2 / 2) * math.sqrt(factorial(m) * factorial(n)) * sum(terms)


def birth_amplitude(contact, tau):
    left, singular, right_h = np.linalg.svd(contact, full_matrices=False)
    assert singular.max() < 1 + 1e-12
    return -1j * (left * np.sin(tau * singular)) @ right_h


def direct_amplitude(contact, tau):
    out_size, in_size = contact.shape
    hamiltonian = np.zeros((in_size + out_size, in_size + out_size), dtype=complex)
    hamiltonian[in_size:, :in_size] = contact
    hamiltonian[:in_size, in_size:] = contact.conj().T
    levels, basis = np.linalg.eigh(hamiltonian)
    unitary = (basis * np.exp(-1j * tau * levels)) @ basis.conj().T
    return unitary[in_size:, :in_size]


def interference(amps):
    a, b = amps[:2, 0]
    return 2 * (a.conjugate() * b).imag / (abs(a) ** 2 + abs(b) ** 2)


def run():
    cfg = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8'))
    original = json.loads((HERE / cfg['birth_energies_source']).read_text(encoding='utf-8'))
    roles = original['additional_matter_dictionary']
    gap = (2 * roles['C']['pinned_energy'] - roles['N']['pinned_energy']
           + original['electric_energy_per_flux_squared'])
    quantum = cfg['cavity_quantum_Estar']
    debit = round(gap / quantum)
    level = cfg['total_quanta_above_N']
    assert debit * quantum == gap and debit <= level <= cfg['battery_max_quanta']
    nout = level - debit + 1
    nin = level + 1
    x = cfg['illustrative_coupling_squared_x']
    tau = cfg['illustrative_hT']
    cap = cfg['independent_hT_upper_bound']
    resolution = cfg['per_trial_probability_absolute_readout_budget']
    assert x == 1 and 0 < tau <= cap

    z = 1j * math.sqrt(x)
    contact = np.array([[displacement(n, m, z) for m in range(nin)] for n in range(nout)])
    conjugate = contact.conjugate()
    phase = (-1.) ** (np.arange(nout)[:, None] - np.arange(nin)[None, :])
    assert np.max(abs(conjugate - phase * contact)) < 1e-13
    amplitudes = birth_amplitude(contact, tau)
    other_charge = birth_amplitude(conjugate, tau)
    assert np.max(abs(other_charge - phase * amplitudes)) < 2e-13
    assert np.max(abs(direct_amplitude(contact, tau) - amplitudes)) < 5e-13
    assert np.linalg.norm(amplitudes + 1j * tau * contact, ord=2) <= tau**3 / 6
    assert abs(contact[1, 1]) < 1e-15

    # The neutral unitary permutes two incoming levels of the SAME total energy.
    swap = list(range(nin))
    swap[1], swap[3] = swap[3], swap[1]
    competitor = contact[:, swap]
    competing_amplitudes = birth_amplitude(competitor, tau)
    assert np.max(abs(competing_amplitudes - amplitudes[:, swap])) < 2e-13
    assert abs(abs(competitor[1, 1]) ** 2 - 2 / (3 * math.e)) < 1e-13
    for trial_time in (0.04, 0.75, 2.0):
        assert np.max(abs(birth_amplitude(competitor, trial_time)[:, 0]
                          - birth_amplitude(contact, trial_time)[:, 0])) < 2e-13

    probs = np.abs(amplitudes) ** 2
    abs_err = cap**3 / 6
    lower = np.sqrt(np.maximum(0, probs[:2, 0] - resolution)) - abs_err
    upper = np.sqrt(probs[:2, 0] + resolution) + abs_err
    assert lower.min() > 0
    xmin, xmax = (lower[1] / upper[0]) ** 2, (upper[1] / lower[0]) ** 2
    tmin = lower[0] * math.exp(xmin / 2)
    tmax = min(cap, upper[0] * math.exp(xmax / 2))
    assert xmin <= x <= xmax and tmin <= tau <= tmax
    one_bound = (tmax * math.exp(-xmin / 2) * max(1 - xmin, xmax - 1) + abs_err) ** 2
    two_lo = max(0, tmin * math.exp(-xmax / 2) * xmin / math.sqrt(2) - abs_err) ** 2
    two_hi = (tmax * math.exp(-xmin / 2) * xmax / math.sqrt(2) + abs_err) ** 2
    counter_p = abs(competing_amplitudes[1, 1]) ** 2
    assert probs[1, 1] <= one_bound < counter_p - 2 * resolution
    assert two_lo <= probs[2, 0] <= two_hi
    assert np.allclose([interference(amplitudes), interference(other_charge)], [1, -1], atol=1e-11)

    def numbers(*values):
        return [round(float(v), 10) for v in values]

    return {
        "contact_gap_and_oscillator_quantum_Estar": numbers(gap, quantum),
        "shell_in_and_out_dimensions": [nin, nout],
        "battery_work_Estar_for_0_to_0_1_2": numbers(gap, gap + quantum, gap + 2 * quantum),
        "vacuum_to_pair_n0_n1_n2_probabilities_per_trial": numbers(*probs[:3, 0]),
        "energy_only_receiver_errors_common_to_both_signs": "no ideal sign dependence",
        "finite_time_amplitude_error_cap": round(abs_err, 10),
        "x_from_two_inexact_training_probabilities": numbers(xmin, xmax),
        "hT_from_training_and_prior_cap": numbers(tmin, tmax),
        "heldout_vacuum_to_two_true_probability_enclosure": numbers(two_lo, two_hi),
        "heldout_one_to_one_covariant_probability_upper": round(float(one_bound), 10),
        "one_to_one_actual_covariant_and_competing_per_trial": numbers(probs[1, 1], counter_p),
        "one_to_one_competitor_short_time_coefficient": round(2 / (3 * math.e), 10),
        "total_probability_pair_and_n0_or_1_after_vacuum": round(float(probs[:2, 0].sum()), 10),
        "charge_resolved_joint_two_arm_fringe_on_accepted_events": numbers(
            interference(amplitudes), interference(other_charge)),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    result = run()
    path = HERE / 'results.json'
    if parser.parse_args().check:
        assert result == json.loads(path.read_text(encoding='utf-8')), 'Stored results differ'
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('1919', hashlib.sha256(path.read_bytes()).hexdigest()[:12])
