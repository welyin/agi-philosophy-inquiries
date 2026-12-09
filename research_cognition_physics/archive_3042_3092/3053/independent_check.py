"""Helium spectra, secant partial volumes and a held-out pressure; no primary code imports."""
import argparse
import itertools
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = {
    'spectra_url': 'https://arxiv.org/pdf/2012.09067',
    'tables_I_II_III_V': {
        'p_bar': [2.01, 5.01, 10.01],
        'p_margin_bar': 0.02,
        'n_angstrom_minus3': [0.022334, 0.022983, 0.023889],
        'maxon_meV': [1.212, 1.236, 1.260],
        'roton_meV': [0.7307, 0.7148, 0.6895],
        'energy_margin_meV': 0.001,
    },
    'meV_J': 1.602176634e-22,
}


def spread(x, dx):
    return x-dx, x+dx


def box_line(table, key):
    # Deterministic corner enclosure; same p0 is used in denominator and numerator.
    p, dp = table['p_bar'], table['p_margin_bar']
    e, de = table[key], table['energy_margin_meV']
    preds = [a+(b-a)*(z-x)/(y-x)
             for x,y,z,a,b in itertools.product(*(spread(v,dp) for v in p),
                spread(e[0],de),spread(e[1],de))]
    return {'central_prediction':e[0]+(e[1]-e[0])*(p[2]-p[0])/(p[1]-p[0]),
            'prediction_box':[min(preds),max(preds)], 'holdout_box':spread(e[2],de)}


def compute():
    t = DATA['tables_I_II_III_V']
    p, dp, e, n = t['p_bar'], t['p_margin_bar'], t['energy_margin_meV'], t['n_angstrom_minus3']
    dp0 = p[-1]-p[0]
    # meV/bar -> A^3 using 1 bar = 1e5 Pa and 1 A^3=1e-30 m^3.
    c = DATA['meV_J'] / 1e5 / 1e-30
    diffs = {name:t[name+'_meV'][-1]-t[name+'_meV'][0] for name in ('roton','maxon')}
    diffs['roton_minus_maxon'] = diffs['roton']-diffs['maxon']
    out = {}
    for key,d in diffs.items():
        half_width = 4*e if key=='roton_minus_maxon' else 2*e
        volumes = [c*y/x for y,x in itertools.product(spread(d,half_width),spread(dp0,2*dp))]
        numbers = [-vol * density for vol,density in itertools.product(volumes,(n[0],n[-1]))]
        out[key] = {'secant_volume_A3':c*d/dp0, 'secant_volume_box_A3':[min(volumes),max(volumes)],
                    'chem_potential_window_mean_atom_number_bound':[min(numbers),max(numbers)]}
    hold = {key:box_line(t,key+'_meV') for key in ('roton','maxon')}
    assert hold['roton']['prediction_box'][0] < t['roton_meV'][-1] < hold['roton']['prediction_box'][1]
    assert hold['maxon']['prediction_box'][0] > hold['maxon']['holdout_box'][1]
    assert out['roton_minus_maxon']['chem_potential_window_mean_atom_number_bound'][0] > 0.37
    return {'data':DATA, 'window':out, 'pressure_holdout':hold,
            'maxon_gap_after_all_enclosures_meV':hold['maxon']['prediction_box'][0]-hold['maxon']['holdout_box'][1]}


def round_floats(obj):
    if isinstance(obj, dict):
        return {k:round_floats(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):
        return [round_floats(v) for v in obj]
    return float(format(obj,'.12g')) if isinstance(obj,float) else obj


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    switches = args.add_mutually_exclusive_group(required=True)
    switches.add_argument('--write',action='store_true')
    switches.add_argument('--check',action='store_true')
    cfg = args.parse_args()
    result = round_floats(compute())
    file = BASE/'independent_results.json'
    if cfg.write:
        with file.open('x',encoding='utf8',newline='\n') as dst:
            dst.write(json.dumps(result,indent=2)+'\n')
    else:
        assert json.loads(file.read_bytes()) == result
        print('3053 independent helium spectral derivatives, redistribution sign and pressure holdout verified.')
