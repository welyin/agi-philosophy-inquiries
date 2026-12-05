"""Compare the original birth with material site-charge generators and with an explicit two-carrier router."""
import argparse
import hashlib
import itertools
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = I[::-1].copy()
P0, P1 = (np.diag(x) for x in ([1, 0], [0, 1]))


def product(*matrices):
    result = np.ones((1, 1))
    for matrix in matrices:
        result = np.kron(result, matrix)
    return result


def evolve(h, time):
    levels, basis = np.linalg.eigh(h)
    return (basis * np.exp(-1j*time*levels)) @ basis.conj().T


def check_encoded_charge(config):
    old = runpy.run_path(str(HERE.parent/'../archive_1893_1929/1917'/'check.py'))
    old_config = json.loads((HERE/config['seed']).read_bytes())
    encoder, ybasis = old['verify_exact_group'](old_config)
    q = ybasis @ (P0-P1) @ ybasis.conj().T
    seed = encoder @ ybasis
    np.testing.assert_allclose(product(q,I) @ seed, seed @ (P0-P1), atol=1e-12)
    # Physical ordering: neutral doublet tag, position of electron, position of hole.
    start = np.column_stack((np.eye(8)[:,0], np.eye(8)[:,4]))
    # Signed site charge in e, after subtracting the empty-semiconductor reference.
    charge = product(I,I,P0) - product(I,P0,I)
    route_h = product(P0,X,I) + product(P1,I,X)
    route = evolve(route_h, math.pi/2)
    separated = route @ start
    np.testing.assert_allclose(charge @ separated, separated @ (P0-P1), atol=1e-12)
    assert np.allclose(np.abs(separated[[2,5],[0,1]]), 1)
    # An ordinary spin-preserving one-way separation retains unknown states on both spins
    # (encoded as the neutral tag here) but both components now carry the same left charge.
    ordinary = evolve(product(I,X,I), math.pi/2) @ start
    np.testing.assert_allclose(charge @ ordinary, ordinary, atol=1e-12)
    rows = {}
    probe = np.ones(2)/math.sqrt(2)
    for theta in (0.15, math.pi/4, math.pi/2):
        field = evolve(charge, theta)
        observed = separated.conj().T @ field @ separated
        target = seed.conj().T @ evolve(product(q,I),theta) @ seed
        np.testing.assert_allclose(observed, target, atol=1e-12)
        complete = route.conj().T @ field @ separated
        np.testing.assert_allclose(complete, start @ target, atol=1e-12)
        rows[f'{theta:.9f}'] = {
            'two_way_return_to_original_plus':round(float(abs(probe @ observed @ probe)**2), 10),
            'one_way_return_to_original_plus':round(float(abs(probe @ ordinary.conj().T @ field @ ordinary @ probe)**2),10),
        }
    return rows


def speed_limit(config):
    # Include noncommuting calibrated blank controls and a separate idle partner.
    rng = np.random.default_rng(1968)
    q = np.diag([0.,0.,1.,1.])
    theta = math.pi * config['relative_pulse_area_in_pi']
    minimum = 1.
    for _ in range(config['seeded_null_tests']):
        sample = rng.normal(size=8) + 1j*rng.normal(size=8)
        sample /= np.linalg.norm(sample)
        warm, blank = np.eye(4), np.eye(4)
        for sign in (1, -1, 1, 1):
            h = rng.normal(size=(4,4)) + 1j*rng.normal(size=(4,4))
            h = (h+h.conj().T)/2
            blank = evolve(h, .25) @ blank
            warm = evolve(h+sign*theta*q, .25) @ warm
        amplitude = np.vdot(sample, product(blank.conj().T @ warm,I) @ sample)
        minimum = min(minimum, abs(amplitude)**2)
        assert abs(amplitude)**2 >= math.cos(theta/2)**2-1e-12
    return minimum


def calculate(config):
    theta = math.pi * config['relative_pulse_area_in_pi']
    delta = config['area_relative_uncertainty']
    read = config['absolute_read_probability_error']
    robust_null = math.cos(theta*(1+delta)/2)**2 - read
    target_cap = math.sin(theta*delta)**2 + read
    blank_return = .99
    common_effect_floor = math.cos(math.acos(math.sqrt(blank_return))+theta/2)**2
    assert robust_null > target_cap
    leak = {}
    # Impulsive/frozen orientations only, unlike the driven bound above.
    for allowance in config['reverse_order_leakage']:
        floor = max(0., 1-2*allowance)**2/2
        # Extremal weights are (reverse, zero, forward) = (d,1/2-d,1/2).
        weights = [allowance, .5-allowance, .5]
        entry = np.dot(weights, np.exp(1j*np.array([-1,0,1])*theta))
        assert np.isclose(abs(entry)**2, floor)
        leak[str(allowance)] = round(floor, 10)
    hbar_mev_ps = .6582119569
    required_bias = theta*hbar_mev_ps/config['example_weak_gate_duration_ps']
    return {'original_seed_and_physical_router':check_encoded_charge(config),
            'one_sided_exact_fidelity_floor':round(math.cos(theta/2)**2,10),
            'random_noncommuting_examples_smallest_return':round(speed_limit(config),10),
            'observed_one_sided_floor_with_design_errors':round(robust_null,10),
            'observed_ideal_signed_ceiling_with_design_errors':round(target_cap,10),
            'common_effect_return_floor_at_measured_0p99_blank_exact_action':round(common_effect_floor,10),
            'frozen_three_charge_sector_leakage_lower_bounds':leak,
            'one_ns_bias_energy_micro_eV':round(1000*required_bias,9),
            'one_ns_nominal_field_difference_V_per_cm':round(required_bias/(.1*config['nominal_dipole_nm'])*1000,9)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    checking = parser.parse_args().check
    result = calculate(json.loads((HERE/'inputs.json').read_bytes()))
    wire = json.dumps(result, indent=2)+'\n'
    file = HERE/'results.json'
    if checking:
        assert result == json.loads(file.read_bytes())
    else:
        file.write_text(wire, encoding='utf8')
    print('1968 primary', hashlib.sha256(wire.encode()).hexdigest()[:12])
