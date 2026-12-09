"""Conserved energy offsets of coherent exchange and conditional isotope predictions."""
import argparse
import itertools
import json
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def matrix_checks(cfg):
    a, z = (np.array(cfg[k]) for k in ('A', 'Z'))
    sparse = np.array(cfg['observed_at_one_station'])
    full = np.vstack((sparse, cfg['additional_end_to_end_balances']))
    dimensions = [len(a)-int(np.linalg.matrix_rank(r)) for r in (sparse, full)]
    assert dimensions == [4, 2]
    assert not np.any(full @ np.column_stack((a, z)))
    offset = np.array([0, 0, 0, 1, 1, 0, 0])
    assert not np.any(sparse @ offset) and np.any(full @ offset)

    # A two-state Hilbert sector for each coherently addressed contact.
    # The exact B energies on its endpoints include all retained matter.
    amplitudes = np.array([1, .7j, .4+.2j, .9, .3j])
    def commutator_squared(rows, charges):
        operator = np.zeros((2*len(rows), 2*len(rows)), dtype=complex)
        diagonal = []
        for j,(row,amp) in enumerate(zip(rows,amplitudes)):
            diagonal.extend([np.maximum(row, 0)@charges, np.maximum(-row, 0)@charges])
            operator[2*j, 2*j+1] = amp
            operator[2*j+1, 2*j] = amp.conjugate()
        b = np.diag(diagonal)
        value = np.linalg.norm(b@operator-operator@b)**2
        expected = 2*np.sum(abs(amplitudes[:len(rows)])**2*(rows@charges)**2)
        assert np.isclose(value, expected)
        return float(value)

    comm = {name: [commutator_squared(rows, q) for rows in (sparse,full)]
            for name,q in [('conserved_A_minus_Z',a-z),('conserved_Z',z),('silicon_only',offset)]}
    assert comm['silicon_only'][1] > 1 and comm['silicon_only'][0] == 0
    # Rank witness for the absence of any further independent offsets in this catalogue.
    witness = int(round(np.linalg.det(full[:,2:])))
    assert abs(witness) == 1
    return {'null_dimensions': dimensions, 'nonseed_minor_determinant': witness,
            'extra_silicon_offset_residuals': (full@offset).tolist(),
            'quantum_contact_commutator_norm_squared': comm}


def isotope_forecast(cfg):
    prev = runpy.run_path(str(HERE/'../../archive_2915_2952/2950/check.py'))
    calib = json.loads((HERE/cfg['calibration']).read_bytes())
    torsion = calib['torsion']
    coords = prev['coefficient_table'](torsion['table1'],'B','Z')
    vals = list(torsion['table3'].values())
    y = np.array([row['eta'] for row in vals])
    width = np.array([row['width'] for row in vals])
    # Ground rows alone give individual coefficient bounds including author-table rounding.
    # The same positive determinant at all composition corners bounds Cramer's ratios.
    eps = torsion['rounded_composition_width']
    ground = prev['matrix'](coords)
    coefficients = []
    for signs in itertools.product((-eps,eps), repeat=6):
        rows = prev['matrix'](coords + np.array(signs).reshape(3,2))
        assert np.linalg.det(rows) > 0
        for observed in prev['corners'](y-width,y+width):
            coefficients.append(np.linalg.solve(rows,observed))
    maxima = np.max(np.abs(coefficients),axis=0)
    pad_ground = 2*eps*sum(maxima)
    satellite = calib['satellite']
    pad_sat = satellite['table_pair_round_width']*sum(maxima)
    sat_hw = satellite['stat']+satellite['sys']+pad_sat
    sat_strip = satellite['eta_Ti_alloy_minus_Pt_alloy']+np.array([-sat_hw,sat_hw])
    ground_domain = [y-width-pad_ground,y+width+pad_ground]
    sat_weights = prev['weights'](ground,satellite['delta_B_Z_fayet_table_II'])
    forecasts = {}
    for name, (z, a, m, sm, a2, m2, sm2) in cfg['pair_masses_u'].items():
        def difference(first, second):
            return np.array([a/first-a2/second,z*(1/first-1/second)])
        target = difference(m,m2)
        target_motion = np.max([abs(difference(v,w)-target)
                                for v in (m-sm,m+sm) for w in (m2-sm2,m2+sm2)],axis=0)
        pad = target_motion @ maxima
        weights = prev['weights'](ground,target)
        projections = [weights@v for v in prev['corners'](*ground_domain)]
        conditioned = prev['slice_bounds'](sat_weights,ground_domain,sat_strip,weights)
        forecasts[name] = {'A_over_mass_and_Z_over_mass_contrast':target.tolist(),
                           'ground_central_in_1e-13':float(weights@y),
                           'ground_outer_in_1e-13':[min(projections)-pad,max(projections)+pad],
                           'ground_and_orbit_outer_in_1e-13':[conditioned[0]-pad,conditioned[1]+pad]}
    return forecasts


def calculate(cfg):
    return {'quantum_and_rank_checks':matrix_checks(cfg),'prospective_pairs':isotope_forecast(cfg)}


def verify(found, saved):
    if isinstance(found, dict):
        assert found.keys() == saved.keys()
        for key in found:
            verify(found[key],saved[key])
    else:
        np.testing.assert_allclose(found,saved,rtol=1e-9,atol=1e-10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check',action='store_true')
    mode.add_argument('--write',action='store_true')
    args = parser.parse_args()
    data = calculate(json.loads((HERE/'inputs.json').read_bytes()))
    path = HERE/'results.json'
    if args.write:
        with path.open('x',encoding='utf8',newline='\n') as out:
            out.write(json.dumps(data,indent=2,allow_nan=False)+'\n')
    else:
        verify(data,json.loads(path.read_bytes()))
        print('3042 exchange commutants, rank witnesses and isotope forecasts verified.')
