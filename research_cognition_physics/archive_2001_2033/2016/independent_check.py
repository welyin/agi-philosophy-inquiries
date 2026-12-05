"""Can a two-window clock distinguish a returned stock from a fresh one?"""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def rounded(value):
    return round(float(value), 12) + 0.0


def source_histories():
    source = runpy.run_path(str(STAGE / '2014' / 'independent_check.py'))
    distributions = {}
    for model, multiplicities in source['MULT'].items():
        inventory = Counter()
        for (low, high), copies in multiplicities.items():
            end = source['trial'](low, high, True)
            assert end[2] == 0 and end[1] == 1
            inventory[end[-1]-1] += copies * source['DIM'][low] * source['DIM'][high]
        assert sum(inventory.values()) == 108
        distributions[model] = {d: Fraction(n, 108) for d, n in inventory.items()}
    return distributions


def geometries():
    static = runpy.run_path(str(STAGE / '../archive_1855_1892/1859' / 'check.py'))['solve_static']
    setup = json.loads((STAGE / '2002' / 'inputs.json').read_bytes())['geometry_lengths_in_independent_unit_L0']
    def length(key):
        return float(Fraction(setup[key]))
    r1 = length('inner_radius')
    r2 = length('outer_radius')
    rdet = length('detector_radius')
    mass = length('total_ADM_mass')
    base = length('inner_base_mu')
    gap = length('proper_mass_length_per_real_energy_gap')
    rref = json.loads((STAGE / '../archive_1855_1892/1859' / 'inputs.json').read_bytes())['radii']['reference']
    baseline = static(base, mass, r1, r2, rref, {'clock': rdet})
    outer0 = baseline['outer']['proper']
    records = {}
    for d in (-1, 0, 1):
        sol = static(base + d*gap, mass, r1, r2, rref, {'clock':rdet, 'outside':rref})
        outer = sol['outer']['proper']
        balance = (outer-outer0) + d*gap
        assert abs(sol['inner']['proper'] - base - d*gap) < 1e-11
        assert abs(sol['clock_sq']['outside']-1) < 1e-12
        records[d] = dict(rate=float(np.sqrt(sol['clock_sq']['clock'])), outer=outer,
                          binding_reserve=balance, inner_pressure_ratio=sol['inner']['pressure_over_density'],
                          outer_pressure_ratio=sol['outer']['pressure_over_density'])
    return records


def echo_experiment(distribution, rates, pulse_time, fresh):
    # Frequencies are independently calibrated against the same exterior clock.
    # Work in its baseline rotating frame. A common phase cancels between windows.
    phase = {k:pulse_time*(v-rates[0]) for k,v in rates.items()}
    swap = np.array([[0.,1.],[1.,0.]])
    plus = np.full(2,1/np.sqrt(2))
    def free(k):
        return np.diag(np.exp(0.5j*phase[k]*np.array([1.,-1.])))
    assert sum(distribution.values()) == 1
    cosine = 0.
    changed = Fraction(0)
    for d1,d2 in itertools.product(distribution, repeat=2):
        weight = distribution[d1]*distribution[d2] if fresh else distribution[d1]*int(d1 == d2)
        state = free(d2) @ swap @ free(d1) @ plus
        signal = float(np.vdot(state, swap @ state).real)
        assert abs(signal-np.cos(phase[d1]-phase[d2])) < 1.e-12
        cosine += float(weight)*signal
        changed += weight*(d1 != d2)
    one_window = sum(float(p)*np.exp(1j*phase[k]) for k,p in distribution.items())
    expected = abs(one_window)**2 if fresh else 1.
    assert abs(cosine-expected) < 1.e-12
    contrast = [1.-np.cos(v-w) for k,v in phase.items() for l,w in phase.items() if k<l]
    deficiency = max(0., 1.-cosine)
    low = max(0., deficiency/max(contrast))
    high = min(1., deficiency/min(contrast))
    assert low-1.e-12 <= float(changed) <= high+1.e-12
    return dict(x_readout=rounded(cosine), minus_probability=rounded((1-cosine)/2),
                actual_change=str(changed), change_lower=rounded(low),change_upper=rounded(high),
                one_window_x=rounded(one_window.real),one_window_y=rounded(one_window.imag),
                contrast_range=[rounded(min(contrast)),rounded(max(contrast))])


def calculate():
    source = source_histories()
    geometry = geometries()
    rates = {k:v['rate'] for k,v in geometry.items()}
    # Only the plus and minus test loads are used to choose the duration. Equal
    # spacings would put all three phases on separate cube roots of unity.
    pulse_time = 4*np.pi/(3*abs(rates[1]-rates[-1]))
    tests = {model:{name:echo_experiment(hist,rates,pulse_time,fresh) for name,fresh in (('same',False),('fresh',True))}
             for model,hist in source.items()}
    assert tests['crossed']['fresh']['actual_change'] == '2/3'
    assert tests['crossed']['fresh']['minus_probability'] > .49
    assert tests['matched']['fresh']['actual_change'] == '0'
    return dict(rate_and_material_by_work_displacement={str(k):{n:rounded(w) for n,w in v.items()} for k,v in geometry.items()},
                omega_times_exterior_duration=rounded(pulse_time), clock_tests=tests)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args = parser.parse_args()
    output = (json.dumps(calculate(),indent=2)+'\n').encode()
    path = HERE / 'independent_results.json'
    if args.check:
        if path.read_bytes() != output:
            raise ValueError('Clock or sector replay differs from the saved result')
    else:
        path.write_bytes(output)
    print('2016 independent',hashlib.sha256(output).hexdigest()[:12])
