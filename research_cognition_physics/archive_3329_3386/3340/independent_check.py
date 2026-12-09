"""Independent same-theory control: embedded Cartan pulse and monopole cross section."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def verify():
    src = json.loads((HERE / 'inputs.json').read_text(encoding='utf8'))
    main = json.loads((HERE / 'results.json').read_text(encoding='utf8'))
    charge_axis = np.diag([1., 1., 1., -3.]) / np.sqrt(12)
    commutators, cross_energies = [], []
    for i in range(3):
        for j in range(i + 1, 3):
            edge = np.zeros((4, 4), complex)
            edge[i, j] = 1
            for generator in [edge + edge.T, 1j * (edge - edge.T),
                              edge @ edge.T - edge.T @ edge]:
                commutators.append(np.linalg.norm(charge_axis @ generator - generator @ charge_axis))
                cross_energies.append(abs(np.trace(charge_axis @ generator)))
    edge34 = np.zeros((4, 4))
    edge34[2, 3] = 1.
    dm = np.linalg.norm(charge_axis @ edge34 - edge34 @ charge_axis)
    assert max(commutators + cross_energies) < 1e-13 and dm > 1.
    # Compact, right-moving physical Maxwell field of width 2, in c=1 units.
    z = np.linspace(-1., 1., 8193)
    intensity = np.cos(np.pi * z / 2) ** 8
    dz = z[1] - z[0]
    energy = float(dz * (sum(intensity) - (intensity[0] + intensity[-1]) / 2))
    assert np.isclose(energy, 70 / 128, atol=1e-12)
    polar_min, polar_max = np.deg2rad([4., 7.])
    rows = []
    for run in main['scattering']:
        pair = run['pair']
        if pair[1] - pair[0] != 1:
            continue
        reduced_mass = np.prod([src['neutral_masses'][i-1] for i in pair]) / sum(
            src['neutral_masses'][i-1] for i in pair)
        c = 1 / src['electric_coupling_squared_over_pi']
        q = (run['electric_integers'][0] - run['electric_integers'][1]) / 2
        v = src['relative_incoming_speed']
        length = c / (2 * reduced_mass) * (1 + (q / (c * v)) ** 2)
        theta = 2 * np.arctan(length / src['impact_parameter'])
        assert abs(np.rad2deg(theta) - run['scattering_degrees']) < 1e-11
        exact_bin = np.pi * length ** 2 * (1 / np.tan(polar_min / 2) ** 2 - 1 / np.tan(polar_max / 2) ** 2)
        x, weights = np.polynomial.legendre.leggauss(24)
        angles = (polar_min + polar_max + x * (polar_max - polar_min)) / 2
        bin_from_differential = (np.pi * (polar_max - polar_min) *
                                 np.dot(weights, np.sin(angles) * length**2 / (4 * np.sin(angles/2)**4)))
        assert np.isclose(exact_bin, bin_from_differential)
        rows.append({'pair':pair, 'q':q, 'theta_deg':float(np.rad2deg(theta)),
                     'area_in_four_to_seven_degree_bin':float(exact_bin)})
    return {'max_commutator_in_source':max(commutators), 'max_stress_cross_trace':max(cross_energies),
            'charged_34_readout_commutator':float(dm), 'pulse_energy_per_area':energy,
            'free_pulse_arrival_at_z20_and_120':[20., 120.], 'extra_delay_due_to_source':0., 'annuli':rows}


def compare(now, old):
    if isinstance(now, dict):
        return now.keys() == old.keys() and all(compare(value, old[key]) for key, value in now.items())
    if isinstance(now, list):
        return len(now) == len(old) and all(compare(x, y) for x, y in zip(now, old))
    return bool(np.isclose(now, old, rtol=1e-10, atol=1e-12))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    check = parser.parse_args().check
    result = verify()
    target = HERE / 'independent_results.json'
    if check:
        assert compare(result, json.loads(target.read_text(encoding='utf8')))
        print('3340 commuting gauge pulse and angle-integrated cross sections verified')
    else:
        target.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
