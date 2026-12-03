"""Ordered physical transports on two charge-preserving cells and their path-control counts."""

import argparse
from collections import deque
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
IDENT = np.eye(3, dtype=complex)


def nice(x):
    return 0.0 if abs(x) < 5e-12 else float(f'{x:.11g}')


def pair(z):
    return [nice(z.real), nice(z.imag)]


def gate_as_transporter(t, name, phases):
    z = np.diag(np.exp(2j * np.pi * t * np.array(phases)))
    if name == 'V':
        return z
    fourier = np.exp(2j * np.pi * np.outer(np.arange(3), np.arange(3)) / 3) / np.sqrt(3)
    return fourier.conj().T @ z @ fourier


def pulse(link, inverse):
    # The two blocks are adjacent *physical* (position, flux) states, related by one link shift.
    zeros = np.zeros_like(link)
    h = np.block([[zeros, link.conj().T], [link, zeros]])
    ev, basis = np.linalg.eigh(h)
    dt = -math.pi / 2 if inverse else math.pi / 2
    unitary = (basis * np.exp(-1j * ev * dt)) @ basis.conj().T
    assert np.linalg.norm(unitary[:3, :3]) < 1e-12
    return unitary[:3, 3:] if inverse else unitary[3:, :3]


def centre_ok(site, fields, edges):
    # Fixed conjugate partner at base 0; both charges cancel at preparation and return.
    charge = np.zeros(5, int)
    charge[site] += 1
    charge[0] -= 1
    divergence = np.zeros(5, int)
    for e, (a, b) in zip(fields, edges):
        divergence[a] += e
        divergence[b] -= e
    return np.all((divergence - charge) % 3 == 0)


def physical_path(actions, flux, edges, phases):
    fields = np.array(flux)
    site = 0
    transport = IDENT.copy()
    steps = 0
    for name, t in actions:
        start = 0 if name == 'U' else 3
        link = gate_as_transporter(t, name, phases)
        forward = list(range(start, start + 3))
        for inverse, order in [(False, forward), (True, forward[::-1])]:
            for edge in order:
                a, b = edges[edge]
                assert site == (b if inverse else a)
                site = a if inverse else b
                fields[edge] = (fields[edge] + (1 if inverse else -1)) % 3
                assert centre_ok(site, fields, edges)
                step_link = link if (edge == start and not inverse) else IDENT
                transport = pulse(step_link, inverse) @ transport
                steps += 1
        assert site == 0 and np.array_equal(fields, flux)
    return transport, steps


def measured(arm0, arm1):
    neutral = IDENT.reshape(9) / np.sqrt(3)
    history = np.concatenate((np.kron(arm0, IDENT) @ neutral,
                              np.kron(arm1, IDENT) @ neutral)) / np.sqrt(2)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    read = [np.vdot(history, np.kron(k, np.eye(9)) @ history).real for k in (x, y)]
    z = np.trace(arm0.conj().T @ arm1) / 3
    assert np.allclose(read, [z.real, z.imag])
    return {'normalized_complex_order_overlap': pair(z),
            'X_plus': nice((1 + read[0]) / 2), 'Y_plus': nice((1 + read[1]) / 2)}


def heisenberg_elements():
    # Triple (a,b,c) is omega**c X**a Z**b, ZX=omega XZ.
    seen = {(0, 0, 0)}
    queue = deque(seen)
    while queue:
        a, b, c = queue.popleft()
        for da, db in [(1, 0), (0, 1)]:
            new = ((a + da) % 3, (b + db) % 3, (c + b * da) % 3)
            if new not in seen:
                seen.add(new)
                queue.append(new)
    return seen


def finite_both_settings():
    # D(h) X**a, with h a triple of sixth-root exponents. Left-multiply X or V(1/2).
    start = ((0, 0, 0), 0)
    seen = {start}
    queue = deque([start])
    while queue:
        h, a = queue.popleft()
        next_x = ((h[2], h[0], h[1]), (a + 1) % 3)
        next_z = ((h[0], (h[1] + 1) % 6, (h[2] - 1) % 6), a)
        for item in (next_x, next_z):
            if item not in seen:
                seen.add(item)
                queue.append(item)
    assert all(sum(h) % 6 == 0 for h, _ in seen)
    return len(seen)


def calculate():
    data = json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
    old = json.loads((HERE/data['inherited_pair']).read_text(encoding='utf-8'))
    assert old['root_center_charge'] == 2 and 'conjugate' in old['initial_colour']
    phases = data['logarithm_phases_over_2pi']
    edges = data['oriented_edges']
    rows = []
    for u, v in data['held_out_pulse_settings_U_V']:
        theory_u = gate_as_transporter(u, 'U', phases)
        theory_v = gate_as_transporter(v, 'V', phases)
        for x, y in itertools.product(range(3), repeat=2):
            flux = [x] * 3 + [y] * 3
            arm0, steps = physical_path([('U', u), ('V', v)], flux, edges, phases)
            arm1, revsteps = physical_path([('V', v), ('U', u)], flux, edges, phases)
            assert steps == revsteps == 12
            assert np.allclose(arm0, theory_v @ theory_u) and np.allclose(arm1, theory_u @ theory_v)
        theta = 2 * math.pi * v / 3
        z = (2 * np.exp(-1j * theta) + np.exp(2j * theta)) / 3
        assert np.allclose(z, np.trace(arm0.conj().T @ arm1) / 3)
        rows.append({'u': u, 'v': v, 'forward': measured(arm0, arm1), 'swapped': measured(arm1, arm0)})
    # A same-spectrum, genuinely noncommuting real competitor in the same 3D material.
    x = np.roll(IDENT, 1, axis=0)
    a = 2 * math.pi / 3
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    assert np.linalg.norm(x @ rot - rot @ x) > 1
    assert abs(np.trace(x)) < 1e-12 and abs(np.trace(rot)) < 1e-12
    # The actual colour can be left entirely alone while a loaded-only neutral memory
    # implements the two gates. Its final state is the same ray in the two arms.
    clock = gate_as_transporter(1, 'V', phases)
    ready = np.array([1., 0., 0.])
    aux0 = clock @ x @ ready
    aux1 = x @ clock @ ready
    erase = (clock @ x).conj().T
    assert np.allclose(np.outer(aux0, aux0.conj()), np.outer(aux1, aux1.conj()))
    assert np.allclose(erase @ aux0, ready)
    assert abs(abs(np.vdot(ready, erase @ aux1)) - 1) < 1e-12
    false_z = np.vdot(aux0, aux1)
    assert abs(false_z - np.exp(-2j * math.pi / 3)) < 1e-12
    group = heisenberg_elements()
    assert len(group) == 27
    exponent_check = all((3 * a % 3, 3 * b % 3, (3 * c + 3 * a * b) % 3) == (0, 0, 0)
                         for a, b, c in group)
    assert exponent_check
    finite_half = finite_both_settings()
    assert finite_half == 108
    flags = data['bounds_per_orientation']
    budget = (2 * flags['initial_colour_trace_distance'] + 2 * flags['each_whole_path_isometry_norm_error']
              + flags['order_dependent_coherence_gain_complex_drift'] + 2 * flags['absolute_readout_probability_error'])
    sample = math.sqrt(math.log(2 / flags['two_sided_sampling_failure']) /
                       flags['independent_ready_trials_per_orientation'])
    floor = flags['common_gain_real_lower'] * math.sqrt(3) / 2 - budget
    return {'unit_of_time_hbar_over_J': 1, 'ready_pulses_per_arm': 12,
            'total_active_time_per_arm': nice(6 * math.pi),
            'neutral_initial_flux_basis_vectors_checked': 9, 'settings': rows,
            'real_same_individual_spectra': measured(rot @ x, x @ rot),
            'loaded_neutral_memory_false_positive': {'colour_only_overlap': [1, 0],
                'whole_path_loaded_overlap': pair(false_z), 'empty_path_overlap': [1, 0],
                'neutral_marginal_trace_distance_after_common_reset': 0},
            'distinct_endpoint_group_elements': len(group), 'endpoint_group_exponent': 3,
            'finite_group_covering_full_and_half_settings': finite_half,
            'raw_signed_difference_systematic_bound': nice(budget), 'two_sided_sampling_radius': nice(sample),
            'null_abs_empirical_difference_upper_95pct': nice(budget + sample),
            'ideal_candidate_abs_empirical_difference_lower_95pct': nice(floor - sample),
            'ideal_candidate_expected_abs_difference_lower': nice(floor)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = calculate()
    target = HERE/'results.json'
    if args.check:
        if json.loads(target.read_text(encoding='utf-8')) != result:
            raise SystemExit('round 1883 results differ')
    else:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('1883', hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
