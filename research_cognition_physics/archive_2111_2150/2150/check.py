"""Exact disjoint intervals for a gap that increases; independent real-space readout."""
import argparse
import json
from fractions import Fraction
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def poly(x, hopping_squared):
    return x*((x-3)*(x-4)-hopping_squared)-Fraction(9, 4)*(x-4)


def checked_enclosures(bounds, squared_interval):
    enclosed = []
    for lo, hi in bounds:
        left, right = Fraction(lo, 1000), Fraction(hi, 1000)
        ends_left = [poly(left, s) for s in squared_interval]
        ends_right = [poly(right, s) for s in squared_interval]
        assert min(ends_left) > 0 > max(ends_right) or min(ends_right) > 0 > max(ends_left)
        enclosed.append((left, right))
    assert all(enclosed[i][1] < enclosed[i+1][0] for i in (0, 1))
    return enclosed


def evaluate():
    cfg = json.loads((HERE/'inputs.json').read_bytes())
    material = json.loads((HERE/cfg['original_material']).read_bytes())
    n = material['periodic_cells']
    assert n == 8 and cfg['momentum_indices'] == [0, 1]
    assert material['onsite_parent_contact_and_link_pair'] == [0, 3, 4]
    assert material['onsite_birth_g'] == 1.5 and material['assisted_single_material_hops'] == [1., 1.]
    root2_lo, root2_hi = Fraction(1414213, 1000000), Fraction(1414214, 1000000)
    assert root2_lo**2 < 2 < root2_hi**2
    bounds = cfg['rational_root_brackets_in_thousandths']
    roots = [checked_enclosures(bounds[0], (4, 4)),
             checked_enclosures(bounds[1], (2+root2_lo, 2+root2_hi))]
    gap0_max = roots[0][1][1]-roots[0][0][0]
    gap1_min = roots[1][1][0]-roots[1][0][1]
    separation = gap1_min-gap0_max
    error = Fraction(str(cfg['per_line_absolute_error_budget_in_J0']))
    assert separation > 4*error > 0
    H = np.diag(np.tile([0., 3., 4.], n))
    for x in range(n):
        p, c, link = 3*x, 3*x+1, 3*x+2
        right = 3*((x+1) % n)+1
        for i, j, strength in ((p,c,1.5), (c,link,1.), (link,right,1.)):
            H[i,j] = H[j,i] = strength
    energy, vec = np.linalg.eigh(H)
    bins = np.split(np.arange(len(H)), np.where(np.diff(energy) > 1e-9)[0]+1)
    rows = []
    for j in cfg['momentum_indices']:
        state = np.zeros(len(H), dtype=complex)
        state[::3] = np.exp(2j*np.pi*j*np.arange(n)/n)/np.sqrt(n)
        pairs = [(energy[ix].mean(), np.linalg.norm(vec[:,ix].T @ state)**2) for ix in bins]
        visible = [(e,w) for e,w in pairs if w > 1e-10]
        energies, weights = np.array(visible).T
        assert len(weights) == 3 and abs(sum(weights)-1) < 1e-13
        assert all(float(lo) < e < float(hi) for (lo,hi),e in zip(roots[j],energies))
        gaps = np.diff(energies)
        rows.append(dict(momentum_index=j, accessible_levels=np.round(energies,10).tolist(),
                         original_parent_weights=np.round(weights,10).tolist(),
                         adjacent_internal_gaps=np.round(gaps,10).tolist(),
                         lower_middle_parent_return_cosine_amplitude=round(2*weights[0]*weights[1],10)))
    change = rows[1]['adjacent_internal_gaps'][0]-rows[0]['adjacent_internal_gaps'][0]
    return dict(parent_preparations=rows, lower_middle_gap_increase=round(change,9),
                rigorous_lower_bound_on_increase=float(separation),
                remaining_certified_margin_with_four_line_errors=float(separation-4*error))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    result = json.dumps(evaluate(),indent=2)+'\n'
    path = HERE/'results.json'
    if parser.parse_args().check:
        assert path.read_text(encoding='utf8') == result
    else:
        path.write_text(result,encoding='utf8')
    print('exact gap intervals and parent spectral readout verified')
