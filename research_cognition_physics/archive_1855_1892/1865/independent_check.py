"""Recompute local current, separable bound, supply and correlation consumption."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
BASIS = np.eye(4)
NA = np.diag([0, 0, 1, 1])
NB = np.diag([0, 1, 0, 1])


def density(v):
    return np.outer(v, np.conj(v))


def heat_contact(theta, phi=0):
    gate = np.eye(4, dtype=complex)
    gate[1, 1] = gate[2, 2] = np.cos(theta)
    gate[1, 2] = -1j*np.exp(1j*phi)*np.sin(theta)
    gate[2, 1] = -1j*np.exp(-1j*phi)*np.sin(theta)
    return gate


def expectation(state, observable):
    return np.trace(state @ observable).real


def entropy(p):
    return -p*math.log(p) - (1-p)*math.log1p(-p)


def calculate():
    def read(name):
        return json.loads((HERE.parent/name).read_text(encoding='utf-8'))
    material = read('1861/results.json')
    fixture = read('1859/inputs.json')
    mass = read('1859/results.json')['outer_placement']['intermediate_mass']
    a, b = [fixture['radii'][key] for key in ('inner', 'outer')]
    ratio = math.sqrt((1-2*mass/b)/(1-2*mass/a))
    p, gap = material['relay_excited_probability'], material['delivered_line']
    receiver_gap = gap/ratio
    beta = math.log((1-p)/p)/gap
    assert 0 < p < 0.5
    assert abs(1/(1+math.exp(beta*ratio*receiver_gap)) - p) < 1e-14
    energy = gap*NA + ratio*receiver_gap*NB
    gate = heat_contact(np.pi/4)
    assert np.allclose(energy @ gate, gate @ energy)
    zero, one_b, one_a, _ = BASIS
    keep_vacuum = (1-2*p)/(1-p)
    keep = (1-p)**2*keep_vacuum + 2*p*(1-p)
    assert abs(keep - (1-p)) < 1e-14
    cases = {}
    for sign in (-1, 1):
        vector = (one_a - sign*1j*one_b)/np.sqrt(2)
        rho = (1-2*p)*density(zero) + 2*p*density(vector)
        prepared = ((1-p)**2*keep_vacuum*density(zero) + 2*p*(1-p)*density(vector))/keep
        assert np.allclose(prepared, rho)
        after = gate @ rho @ gate.conj().T
        for phase in (0, .33, 1.22):
            for theta in (.23, .48, .7853):
                operation = heat_contact(theta, phase)
                actual = expectation(operation@rho@operation.conj().T-rho, NB)
                assert abs(actual - math.sin(2*theta)*np.imag(np.exp(1j*phase)*rho[2, 1])) < 1e-14
        assert abs(expectation(after - rho, NB) - sign*p) < 1e-14
        assert abs(expectation(after - rho, energy)) < 1e-14
        assert np.allclose(np.diag(after), [1-2*p, p*(1+sign), p*(1-sign), 0])
        cases[str(sign)] = round(receiver_gap*expectation(after-rho, NB), 12)
    # A three-phase shared clock constructs a stationary separable saturator.
    sep = np.zeros((4, 4), complex)
    for phi in 2*np.pi*np.arange(3)/3:
        va = np.array([np.sqrt(1-p), np.exp(1j*phi)*np.sqrt(p)])
        vb = np.array([np.sqrt(1-p), -1j*np.exp(1j*phi)*np.sqrt(p)])
        sep += density(np.kron(va, vb))/3
    assert abs(expectation(gate @ sep @ gate.conj().T-sep, NB) - p*(1-p)) < 1e-14
    assert np.allclose(energy@sep, sep@energy)
    for both in np.linspace(0, p, 101):
        diag = np.diag([1-2*p+both, p-both, p-both, both])
        assert np.allclose(gate@diag, diag@gate)
        assert min(p-both, math.sqrt(both*(1-2*p+both))) <= p*(1-p) + 1e-15
    used = 2*entropy(p)-entropy(2*p)
    relative_ener = -math.log(1-p) + (1-2*p)*math.log((1-2*p)/(1-p)) + 2*p*math.log(2*p/p)
    assert abs(used-relative_ener) < 1e-14
    sep_ceiling = .25 + .004 + .004 + .01
    target_floor = p*math.cos(.08) - .004 - .004 - .01
    return {
        'endpoint': 'outer_placement, static; a-proper-time Killing generator',
        'clock_ratio_b_per_a': round(ratio, 12),
        'local_gap_b': round(receiver_gap, 12),
        'population_each': p,
        'sharp_separable_transfer_in_occupations': round(p*(1-p), 12),
        'all_states_sharp_transfer_in_occupations': p,
        'receiver_signed_local_energy': cases,
        'herald_rate_per_prepared_resonant_pair': round(keep, 12),
        'vacuum_keep': round(keep_vacuum, 12),
        'correlation_consumed_in_nats': round(used, 12),
        'calibrated_separable_read_ceiling': round(sep_ceiling, 12),
        'calibrated_target_read_floor': round(target_floor, 12),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    check = parser.parse_args().check
    results = calculate()
    output = HERE/'independent_results.json'
    if check:
        assert json.loads(output.read_text(encoding='utf-8')) == results
        print('1865 independent PASS')
    else:
        output.write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')
