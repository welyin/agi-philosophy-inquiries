"""Finite-time reciprocal contrasts on a common accepted source/probe route."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
X = np.array([[0., 1.], [1., 0.]])
Y = np.array([[0., -1j], [1j, 0.]])


def verify(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-12, rtol=0.)


def number(value):
    rounded = round(float(value), 10)
    return rounded if rounded else 0.


def pair(value):
    return [number(value.real), number(value.imag)]


def contrasts(states):
    # Rows are unnormalized accepted environment vectors in binary order 00,01,10,11.
    gram = states.conj() @ states.T
    active = gram[2, 3] * gram[1, 0]
    passive = gram[1, 3] * gram[2, 0]
    first_minor = np.linalg.det(gram[np.ix_([2, 1], [2, 1])]).real
    second_minor = np.linalg.det(gram[np.ix_([3, 0], [3, 0])]).real
    bound = np.sqrt(max(0., first_minor) * max(0., second_minor))
    assert abs(active-passive) <= bound + 2e-12
    verify(np.linalg.det(gram[np.ix_([2, 1], [3, 0])]), active-passive)
    return gram, active, passive, bound


def local_correlations(states):
    # Input |+>|+>. Keep the entire all-ready denominator, including all rejected shots.
    reduced = states @ states.conj().T/4
    observables = {name: np.kron(op1, op2) for name, op1, op2 in
                   [('XX', X, X), ('XY', X, Y), ('YX', Y, X), ('YY', Y, Y)]}
    corr = {name: np.trace(reduced @ op).real for name, op in observables.items()}
    diag_plus = corr['XX']-corr['YY']-1j*(corr['XY']+corr['YX'])
    diag_minus = corr['XX']+corr['YY']+1j*(corr['XY']-corr['YX'])
    gram = states.conj() @ states.T
    verify(diag_plus, gram[3, 0])
    verify(diag_minus, gram[2, 1])
    return {name: number(value) for name, value in corr.items()}


def routed_static_fixture(radius):
    # Four different blocks of a time-independent Hermitian Hamiltonian in unit dwell.
    phases = np.array([1., -1j, 1j, -1.], dtype=complex)
    angle = np.arctan(radius)
    states = []
    for phase in phases:
        generator = 1j * angle * np.array([[0., -phase.conjugate()], [phase, 0.]])
        levels, eigenbasis = np.linalg.eigh(generator)
        state = (eigenbasis @ np.diag(np.exp(-1j*levels)) @ eigenbasis.conj().T)[:, 0]
        verify(state, np.array([1., radius*phase])/np.sqrt(1+radius**2))
        states.append(state)
    return np.array(states)


def evaluate_fixture(radius, acceptance):
    states = routed_static_fixture(radius) * np.sqrt(acceptance)[:, None]
    gram, active, passive, bound = contrasts(states)
    verify(abs(active-passive), bound)
    scale = np.sqrt(np.prod(acceptance))
    t = radius**2
    verify(active/scale, (1+1j*t)**2/(1+t)**2)
    verify(passive/scale, (1-1j*t)**2/(1+t)**2)
    return {
        'corner_success_00_01_10_11': [number(g) for g in gram.diagonal().real],
        'active': pair(active), 'passive': pair(passive),
        'modulus_difference': number(abs(active-passive)), 'upper_bound': number(bound),
        'side_visibility_after_calibration': number(np.sqrt(1+t*t)/(1+t)),
        'two_diagonal_visibilities_after_calibration': number((1-t)/(1+t)),
        'phase_mismatch_radians': number(np.angle(active/passive)),
        'product_input_local_correlations_all_ready': local_correlations(states),
    }


def verify_label_filter():
    # The apparatus can flip labels. Reversible old/new comparisons select U_ii.
    rng = np.random.default_rng(2322)
    w, _ = np.linalg.qr(rng.normal(size=(8, 8))+1j*rng.normal(size=(8, 8)))
    fixture_dim = 2
    prepared = np.zeros((4, 4, fixture_dim), dtype=complex)  # data, flags, environment
    expected = []
    for label in range(4):
        prepared[label, label, 0] = .5
        expected.append(w[fixture_dim*label:fixture_dim*(label+1), fixture_dim*label])
    evolved = np.einsum('obid,ifd->ofb',w.reshape(4,2,4,2),prepared)
    syndrome = np.zeros_like(evolved)
    for out in range(4):
        for flag in range(4):
            syndrome[out, flag ^ out] += evolved[out, flag]
    accepted = 2*syndrome[:,0,:]
    verify(accepted, expected)
    verify(np.vdot(syndrome,syndrome), 1.)
    gram, active, passive, bound = contrasts(accepted)
    local_correlations(accepted)
    return {'accepted_mass_of_product_input': number(gram.trace().real/4),
            'contrast_difference': number(abs(active-passive)), 'upper_bound': number(bound)}


def calculate():
    corners = np.array([(s,p) for s in (0,1) for p in (0,1)])
    energy = np.array([2*s + 3*p + .375*s*p for s,p in corners])
    state = np.exp(-1j*energy)[:,None]
    _, active, passive, _ = contrasts(state)
    verify(active, np.exp(-.375j))
    verify(passive, active)
    return {'round': 2322, 'role': 'independent finite-time reciprocal phase test',
            'static_common_energy_scalar_active_passive': pair(active),
            'closed_marker_radius_1_over_3': evaluate_fixture(1/3.,np.ones(4)),
            'same_marker_branch_dependent_acceptance': evaluate_fixture(1/3.,np.array([1.,.64,.81,.49])),
            'closed_marker_radius_1_over_10': evaluate_fixture(.1,np.ones(4)),
            'coherent_survival_flags_full_label_mixing': verify_label_filter(),
            'physical_measurements_performed': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    encoded = (json.dumps(calculate(),ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
    destination = HERE/'independent_results.json'
    if parser.parse_args().check:
        if encoded != destination.read_bytes():
            raise SystemExit('2322 independent replay mismatch')
    else:
        with destination.open('xb') as file:
            file.write(encoded)
    print('2322 independent',hashlib.sha256(encoded).hexdigest()[:12])
