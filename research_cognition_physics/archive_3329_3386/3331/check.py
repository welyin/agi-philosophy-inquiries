"""Kaufman et al. 2014: transfer one pair-contrast calibration to two spin protocols."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def propagated(function, values):
    centers = np.array([v[0] for v in values], dtype=float)
    widths = np.array([v[1] for v in values], dtype=float)
    changes = []
    for i, width in enumerate(widths):
        delta = np.zeros(len(values))
        delta[i] = 1e-5
        changes.append(width * (function(*(centers+delta)) - function(*(centers-delta))) / 2e-5)
    return [float(function(*centers)), math.sqrt(sum(x*x for x in changes))]


def compare(predicted, measured):
    difference = measured[0] - predicted[0]
    width = math.hypot(measured[1], predicted[1])
    return {"prediction": predicted, "reported": measured, "measurement_minus_prediction": difference,
            "difference_over_quadrature_width": difference / width}


def factor(panel, eta):
    return eta if panel == '3A' else eta**2 / 2


def spin_unitary_check():
    # Two indistinguishable paths to one atom in each output. The spin label
    # travels with each atom. This constructs their interference from a mode U.
    mode = np.array([[1, 1j], [1j, 1]])/math.sqrt(2)
    swap = np.eye(4).reshape(2, 2, 4).transpose(1, 0, 2).reshape(4, 4)
    paths = mode[0,0]*mode[1,1]*np.eye(4) + mode[0,1]*mode[1,0]*swap
    effect = paths.conj().T @ paths
    max_error = 0.0
    for theta in np.linspace(0, 2*math.pi, 17):
        pure = np.array([math.cos(theta/2), -1j*math.sin(theta/2)])
        rho = np.outer(pure, pure.conj())
        diagonal = np.diag(np.diag(rho))
        up = np.diag([1, 0])
        for spin, expected in [(np.kron(up, rho), .5*math.sin(theta/2)**2),
                               (np.kron(diagonal, diagonal), .25*math.sin(theta)**2),
                               (np.kron(rho, rho), 0.)]:
            max_error = max(max_error, abs(float(np.trace(effect@spin).real) - expected))
    assert max_error < 1e-13
    return float(max_error)


def box(pair, scale):
    return pair[0]-scale*pair[1], pair[0]+scale*pair[1]


def visibility_box(config, width):
    # For each panel the *same* baseline b enters both M=b(1-v) and A=b v f.
    # Eliminate b by intersecting its three intervals for fixed v; solving
    # their pairwise endpoint inequalities gives the six bounds below.
    calibration = config['calibration_3C']
    blo, bhi = box(calibration['baseline'], width)
    mlo, mhi = box(calibration['minimum'], width)
    limits = {'3C': [1-mhi/blo, 1-mlo/bhi]}
    for panel in config['holdouts']:
        name = panel['id']
        blo, bhi = box(panel['baseline'], width)
        mlo, mhi = box(panel['minimum'], width)
        alo, ahi = box(panel['excursion'], width)
        flo, fhi = [factor(name, e) for e in box(panel['rotation_factor'], width)]
        limits[name] = [max(1-mhi/blo, alo/(bhi*fhi), alo/(alo+mhi*fhi)),
                        min(1-mlo/bhi, ahi/(blo*flo), ahi/(ahi+mlo*flo))]
    low = max(0., *(v[0] for v in limits.values()))
    high = min(1., *(v[1] for v in limits.values()))
    return {"panel_ranges": limits, "common_bounds": [low, high], "nonempty": low <= high}


def calculate(cfg):
    calibration = cfg['calibration_3C']
    visibility = propagated(lambda m,b: 1-m/b, [calibration['minimum'], calibration['baseline']])
    rows = []
    for panel in cfg['holdouts']:
        name = panel['id']
        b, eta = panel['baseline'], panel['rotation_factor']
        multiplier = 1 if name == '3A' else 2
        fp = [multiplier*x for x in panel['Rabi_kHz']]
        minimum = propagated(lambda b,v: b*(1-v), [b, visibility])
        excursion = propagated(lambda b,v,e: b*v*factor(name,e), [b, visibility, eta])
        # Center of mass of two surviving atoms is +/-d/2 or zero after mapping.
        d = cfg['imaging_center_spacing_um']
        def prediction(v, e):
            return -d*d*v*factor(name,e)/8
        moment_pred = propagated(prediction, [visibility, eta])
        moment_obs = propagated(lambda a,b: -d*d*a/(8*b), [panel['excursion'], b])
        rows.append({"panel": name, "frequency_kHz": compare(fp, panel['frequency_kHz']),
                     "raw_minimum": compare(minimum, panel['minimum']),
                     "raw_full_excursion": compare(excursion, panel['excursion']),
                     "highest_split_probability_minus_lowest_split__CM_moment_change_um2": {
                         "predicted": moment_pred, "inferred_from_reported_excursion": moment_obs},
                     "minimum_spin_overlap_in_ideal_visibility_law": 1-factor(name, eta[0])})
    case_b = cfg['holdouts'][1]
    def phase_coherence(a, b, v, e):
        return 1-a/(b*v*factor('3B',e))
    c_values = [case_b['excursion'], case_b['baseline'], visibility, case_b['rotation_factor']]
    corr = propagated(phase_coherence, c_values)
    # Direct two-width bound from reported values, without linearizing visibility.
    ends = [box(pair, 2) for pair in (case_b['excursion'], case_b['baseline'],
            calibration['minimum'], calibration['baseline'], case_b['rotation_factor'])]
    cbox = [phase_coherence(a,b,1-mc/bc,e) for a,b,mc,bc,e in itertools.product(*ends)]
    ranges = {str(w): visibility_box(cfg,w) for w in cfg['box_widths']}
    lo, hi = 0., 2.
    for _ in range(65):
        middle = (lo+hi)/2
        if visibility_box(cfg,middle)['nonempty']:
            hi = middle
        else:
            lo = middle
    assert ranges['1']['nonempty'] and .1 < hi < 1
    return {"calibration_visibility_3C": visibility, "holdout_predictions": rows,
            "common_visibility_rectangular_test": ranges, "first_nonempty_box_width_multiplier": hi,
            "phase_noise_model_real_relative_coherence_3B": corr,
            "two_width_exact_box_for_real_relative_coherence": [min(cbox), max(cbox)],
            "max_spin_mode_matrix_error": spin_unitary_check()}


def rounded(data):
    if isinstance(data, dict):
        return {k: rounded(v) for k,v in data.items()}
    if isinstance(data, list):
        return [rounded(v) for v in data]
    if isinstance(data, float):
        return round(data, 10)
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    config = json.loads((HERE/'inputs.json').read_text(encoding='utf-8'))
    result = rounded(calculate(config))
    file = HERE/'results.json'
    if args.check:
        if result != json.loads(file.read_text(encoding='utf-8')):
            raise SystemExit('3331 results differ')
        print('3331 experimental holdouts verified')
    else:
        file.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
