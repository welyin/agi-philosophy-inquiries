"""First-hit maps, a fluctuating terminal bond and an isolated physical bond echo."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def evolve(h, duration):
    spectrum, frame = np.linalg.eigh(h)
    return (frame * np.exp(-1j * duration * spectrum)) @ frame.conj().T


def chain(strain, material):
    # Site-major, followed by the logical polarization and the static material.
    block = 2 * len(material)
    h = np.zeros((4 * block, 4 * block), complex)
    for edge, strength in enumerate((math.sqrt(3) / 2, 1.0, math.sqrt(3) / 2)):
        hopping = np.eye(block, dtype=complex)
        if edge == 2:
            hopping[len(material):, len(material):] = np.diag(np.exp(1j * strain * material))
        left = slice(edge * block, (edge + 1) * block)
        right = slice((edge + 1) * block, (edge + 2) * block)
        h[right, left] = strength * hopping
        h[left, right] = strength * hopping.conj().T
    return h


def first_detection(strain, material, material_state):
    block = 2 * len(material)
    half = evolve(chain(strain, material), math.pi / 2)
    pending = np.eye(4 * block, dtype=complex)[:, :block]
    bell = np.eye(2, dtype=complex).reshape(4) / math.sqrt(2)
    entangled = np.kron(bell, material_state)  # old partner, traveling bit, marker
    observable = np.kron(np.outer(bell, bell.conj()), np.eye(len(material)))
    entries = []
    for _ in range(2):
        pending = half @ pending
        k = pending[-block:].copy()
        effect = k.conj().T @ k
        p = np.trace(effect).real / block
        assert np.max(np.abs(effect - p * np.eye(block))) < 1e-12
        out = np.kron(np.eye(2), k) @ entangled
        good = np.vdot(out, observable @ out).real
        entries.append((p, good))
        pending[-block:] = 0  # actual failed measurement at this time
    failure = pending.conj().T @ pending
    p_timeout = np.trace(failure).real / block
    assert np.max(np.abs(failure - p_timeout * np.eye(block))) < 1e-12
    assert abs(sum(v[0] for v in entries) + p_timeout - 1) < 1e-12
    return entries, p_timeout


def bond_echo(strain, material, material_state):
    n = len(material)
    eye = np.eye(n, dtype=complex)
    zero = np.zeros_like(eye)
    hop = np.diag(np.exp(1j * strain * material))
    x0 = np.block([[zero, eye], [eye, zero]])
    x1 = np.block([[zero, hop.conj().T], [hop, zero]])
    splitter = evolve(x0, math.pi / 4)
    state = np.concatenate([material_state, np.zeros_like(material_state)])
    # The two unused links are off throughout this separate two-site circuit.
    out = splitter.conj().T @ evolve(x0, math.pi / 2) @ evolve(x1, math.pi / 2) @ splitter @ state
    return float(np.vdot(out[:n], out[:n]).real)


def normalized_force_moments(material, material_state):
    current = np.array([[0, -1j], [1j, 0]])
    force = -np.kron(current, np.diag(material))  # divide by the last bond energy
    current_plus = np.array([1, 1j]) / math.sqrt(2)
    prepared = np.kron(current_plus, material_state)
    out = force @ prepared
    mean = np.vdot(prepared, out).real
    return mean, np.vdot(out, out).real - mean**2


def display(value):
    return float(f'{value:.12g}') if abs(value) > 1e-13 else 0.0


def calculate():
    base = json.loads((HERE.parent / '1861' / 'results.json').read_text(encoding='utf-8'))
    prep = (1 - base['relay_excited_probability'])**2
    source = np.ones(2) / math.sqrt(2)  # purification with a second copy gives identical local answers
    s = math.pi / 60
    rows = {}
    for key, tag in [('rigid', np.zeros(2)), ('opposite_slips', np.array([-20., 20.]))]:
        branches, timeout = first_detection(s, tag, source)
        echo = bond_echo(s / 4, tag, source)
        prob = sum(p for p, _ in branches)
        bell_prob = sum(pos for _, pos in branches)
        chi = np.sum(np.abs(source)**2 * np.exp(1j * s * tag))
        assert abs(bell_prob - prob * (1 + chi.real) / 2) < 1e-12
        time_probabilities = [row[0] for row in branches] + [timeout]
        assert np.allclose(time_probabilities, [1/8, 49/64, 7/64], atol=1e-12, rtol=0)
        echo_chi = 2 * (2 * echo - 1)**2 - 1
        assert abs(chi.real - echo_chi) < 1e-12
        mean, variance = normalized_force_moments(tag, source)
        rows[key] = {
            'first_hit_probabilities_ready': [display(p) for p, _ in branches],
            'timeout_probability_ready': display(timeout),
            'bell_good_by_first_hit_ready': [display(x) for _, x in branches],
            'bell_good_including_timeout_ready': display(bell_prob),
            'conditional_bell_fidelity': display(bell_prob / prob),
            'optimal_half_diamond_including_timeout_ready': display(1 - prob * (1 + abs(chi)) / 2),
            'bell_good_per_independent_two_relay_preparation': display(prep * bell_prob),
            'visibility_at_unused_strain': display(abs(chi)),
            'isolated_bond_echo_probability_at_quarter_strain': display(echo),
            'signed_force_mean_over_last_bond_energy': display(mean),
            'force_variance_over_squared_last_bond_energy': display(variance),
        }
    # Distinct hypotheses have identical force moments but different finite-strain visibilities.
    alt = np.array([-40., 0., 40.])
    weights = np.array([1/8, 3/4, 1/8])
    _, sample_var = normalized_force_moments(alt, np.sqrt(weights))
    assert abs(sample_var - 400) < 1e-11
    alt_chi = np.dot(weights, np.cos(alt * s))
    assert abs(alt_chi - 5/8) < 1e-12
    echo_center = rows['opposite_slips']['isolated_bond_echo_probability_at_quarter_strain']
    echo_prediction_bounds = []
    for error in (-.01, .01):
        measured_cosine = 2 * (echo_center + error) - 1
        echo_prediction_bounds.append(2 * measured_cosine**2 - 1)
    return {'dimensions': [4, 2, 2], 'strain': display(s),
            'heralded_relay_vacuum_probability_if_independent': display(prep), 'models': rows,
            'visibility_range_from_echo_with_abs_probability_error_0.01_binary_symmetric_model':
                [display(x) for x in echo_prediction_bounds],
            'same_variance_alternative': {'B': [-40, 0, 40], 'probabilities': weights.tolist(),
                                          'variance': display(sample_var), 'visibility': display(alt_chi)}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    answer = calculate()
    target = HERE / 'independent_results.json'
    if args.check:
        if answer != json.loads(target.read_text(encoding='utf-8')):
            raise SystemExit('independent results differ')
    else:
        target.write_text(json.dumps(answer, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('1879 independent', hashlib.sha256(json.dumps(answer,sort_keys=True).encode()).hexdigest()[:12])
