"""Three distinct eigenflavors on a registered ring, with no three-body hopping term."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def hamiltonian(size, t, u, phases, seam=True):
    positions = list(itertools.product(range(size), repeat=3))
    index = {pos: k for k, pos in enumerate(positions)}
    h = np.zeros((len(index), len(index)), dtype=complex)
    dh = np.zeros_like(h)
    for i, pos in enumerate(positions):
        h[i, i] = u * sum(pos[a] != pos[b] for a, b in itertools.combinations(range(3), 2))
        for color in range(3):
            nxt = list(pos)
            nxt[color] = (nxt[color] + 1) % size
            j = index[tuple(nxt)]
            fraction = int(pos[color] == size-1) if seam else 1 / size
            hop = -t * np.exp(1j * fraction * phases[color])
            h[j, i] += hop
            h[i, j] += hop.conjugate()
            # Torque coordinate beta varies the first two colors in opposite ways.
            slope = 1j * (1, -1, 0)[color] * fraction * hop
            dh[j, i] += slope
            dh[i, j] += slope.conjugate()
    return h, dh


def spectrum(size, t, u, phases):
    h, derivative = hamiltonian(size, t, u, phases)
    vals, vecs = np.linalg.eigh(h)
    assert np.max(np.abs(h @ vecs - vecs * vals)) < 2e-10
    torque = -np.vdot(vecs[:, 0], derivative @ vecs[:, 0]).real
    return vals, float(torque)


def free_energy(e, temp):
    return e[0] - temp * np.log(np.exp(-(e-e[0])/temp).sum())


def asymptotic(size, t, u, phases):
    flux = np.sum(phases)
    mode = np.arange(size)
    jt = 1.5*t**3/u**2
    volume = 2*jt*(1-np.max(np.cos((flux+2*np.pi*mode)/size)))
    winding = 2*t**size/(2*u)**(size-1)*np.sum(1-np.cos(phases))
    return float(volume), float(winding)


def compute(cfg):
    material = json.loads((HERE/cfg['previous_material']).read_text(encoding='utf8'))
    t = cfg['hopping']
    assert t == material['hopping'] and cfg['pair_costs'][:2] == material['pair_separation_costs']
    angles = {name: np.pi*np.array(turns) for name, turns in cfg['holonomies_in_pi'].items()}
    contract = cfg['finite_energy_contract']
    per_energy = (6*contract['hopping_per_edge'] + 3*contract['pair_cost']
                  + 6*t*contract['angle_per_link'] + contract['additional_loaded_operator_norm']
                  + contract['energy_readout_per_setting'])
    rows = {}
    thermal = {}
    for size in cfg['ring_sizes']:
        data = {}
        for u in cfg['pair_costs']:
            spectra = {}
            details = {}
            for name, phases in angles.items():
                vals, torque = spectrum(size, t, u, phases)
                spectra[name] = vals
                spread, _ = hamiltonian(size, t, u, phases, seam=False)
                np.testing.assert_allclose(vals, np.linalg.eigvalsh(spread), atol=3e-12)
                if name == 'identity':
                    zero = vals[0]
                else:
                    assert vals[0] > zero
                val, wind = asymptotic(size, t, u, phases)
                diff = float(vals[0]-zero)
                details[name] = {'ground_energy': float(vals[0]), 'excitation_gap': float(vals[1]-vals[0]),
                                 'work_from_identity': diff, 'leading_volume_term': val,
                                 'leading_individual_winding_term': wind,
                                 'work_over_leading_sum': diff/(val+wind) if name != 'identity' else 0.0}
                if name == 'traceless':
                    step = 0.0001
                    tangent = np.array([step, -step, 0])
                    minus = spectrum(size, t, u, phases-tangent)[0][0]
                    plus = spectrum(size, t, u, phases+tangent)[0][0]
                    assert abs(torque+(plus-minus)/(2*step)) < 1e-8
                    details[name]['torque'] = torque
                    details[name]['gap_temperature_for_1pct_excited_probability'] = float(
                        (vals[1]-vals[0])/np.log(100*(size**3-1)))
            assert details['traceless']['torque'] < 0
            data[str(u)] = details
            scan = cfg['thermal_scan']
            if size == scan['size'] and u == scan['cost']:
                for temp in scan['temperatures']:
                    free0 = free_energy(spectra['identity'], temp)
                    thermal[str(temp)] = {k: float(free_energy(v, temp)-free0) for k,v in spectra.items()}
        rows[str(size)] = data
        for name in ('traceless','center','scalar'):
            errors = [abs(data[str(u)][name]['work_over_leading_sum']-1) for u in (24, 48, 96)]
            assert errors[2] < 0.55*errors[1] and errors[1] < 0.55*errors[0]
    assert rows['4']['8']['traceless']['work_from_identity'] > 2*per_energy
    assert rows['4']['12']['traceless']['work_from_identity'] > 2*per_energy
    return {'energy_difference_halfwidth': 2*per_energy, 'rings': rows, 'thermal_free_work': thermal}


def compare(a, b, field=None):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k], k)
    else:
        # Tiny high-U work differences are divided by another small number in this ratio alone.
        absolute_tolerance = 2e-6 if field == 'work_over_leading_sum' else 4e-11
        np.testing.assert_allclose(a, b, atol=absolute_tolerance, rtol=3e-10)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true')
    mode.add_argument('--check', action='store_true')
    args = cli.parse_args()
    result = compute(json.loads((HERE/'inputs.json').read_text(encoding='utf8')))
    path = HERE/'results.json'
    if args.write:
        with path.open('x', encoding='utf8') as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write('\n')
    else:
        compare(result, json.loads(path.read_text(encoding='utf8')))
        print('2995: finite ring work, torque, flux gauge, gaps and temperature checked')
