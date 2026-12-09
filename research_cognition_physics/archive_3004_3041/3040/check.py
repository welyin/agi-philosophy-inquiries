"""Compare raw mass and photon measurements while holding out the hardest sulfur line."""
import argparse
import json
from math import hypot
from pathlib import Path

HERE = Path(__file__).resolve().parent


def recoil(energy, rest_energy):
    """Stable evaluation of sqrt(M²c⁴+E²) - Mc²."""
    return energy**2 / (hypot(rest_energy, energy) + rest_energy)


def transition(energy, rest_energy, strength):
    return energy + strength * recoil(energy, rest_energy)


def inverse_transition(total, rest_energy, strength):
    low, high = 0.0, total
    for _ in range(64):
        mid = (low + high) / 2
        if transition(mid, rest_energy, strength) < total:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def prediction(cfg, strength, widths=0, corner=0):
    """corner -1 / 0 / +1 produces a lower bound, central value or upper bound."""
    conversion = cfg['unit_eV_per_u']
    def mass(element, sign):
        return conversion * (cfg['nominal_atom_mass_u'][element] +
                             sign * cfg['daughter_mass_box_halfwidth_u'][element])

    def energies(element, sign):
        return [e + widths * sign * se for e, se in cfg['photon_eV'][element]]

    def defect(element, sign):
        d, sd = cfg['mass_defect_u'][element]
        return d + widths * sign * sd

    # Prediction increases with r, with silicon transitions and with sulfur masses.
    # The deuterium reference enters once, with coefficient 1-r < 0.
    d_si = defect('Si', -corner)
    ratio = defect('S', corner) / d_si
    sum_si = sum(transition(e, mass('Si', -corner), strength)
                 for e in energies('Si', corner))
    d = transition(energies('D', -corner)[0], mass('D', corner), strength)
    # Only the first two sulfur measurements enter the prospective calculation.
    low_s = [e - widths * corner * se for e, se in cfg['photon_eV']['S'][:2]]
    sum_low = sum(transition(e, mass('S', corner), strength) for e in low_s)
    needed = ratio * (sum_si - d) + d - sum_low
    return inverse_transition(needed, mass('S', corner), strength), (sum_si - d) / d_si


def fixed_line_residual(cfg, strength, widths, corner):
    """Conservative extremes of observed transition sum minus predicted sum at fixed k."""
    def total(element, sign):
        rest = cfg['unit_eV_per_u'] * (cfg['nominal_atom_mass_u'][element] -
                                       sign * cfg['daughter_mass_box_halfwidth_u'][element])
        return sum(transition(e + sign * widths * se, rest, strength)
                   for e, se in cfg['photon_eV'][element])

    d_si, s_si = cfg['mass_defect_u']['Si']
    d_s, s_s = cfg['mass_defect_u']['S']
    ratio = (d_s - corner * widths * s_s) / (d_si + corner * widths * s_si)
    return total('S', corner) - ratio * total('Si', -corner) + (ratio - 1) * total('D', corner)


def results(cfg):
    measured, width = cfg['photon_eV']['S'][-1]
    nominal = {}
    boxes = {}
    for k in (0, 1):
        value, scale = prediction(cfg, k)
        nominal[str(k)] = {'predicted_hard_line_eV': value, 'observed_minus_predicted_eV': measured-value,
                           'silicon_calibration_eV_per_u': scale}
    for w in cfg['width_multipliers']:
        cases = {}
        roots = []
        for c in (-1, 1):
            intercept = fixed_line_residual(cfg, 0, w, c)
            slope = fixed_line_residual(cfg, 1, w, c) - intercept
            assert slope < -75
            roots.append(-intercept/slope)
        for k in (0, 1):
            lo, hi = [prediction(cfg, k, w, c)[0] for c in (-1, 1)]
            cases[str(k)] = {'predicted_eV': [lo, hi],
                             'observed_minus_predicted_eV': [measured-w*width-hi, measured+w*width-lo]}
        boxes[str(w)] = {'recoil_strength_outer_interval': roots, 'tests': cases}
    assert boxes['3']['tests']['0']['observed_minus_predicted_eV'][0] > 50
    assert boxes['1']['tests']['1']['observed_minus_predicted_eV'][0] < 0
    assert boxes['1']['recoil_strength_outer_interval'][0] < 1 < boxes['1']['recoil_strength_outer_interval'][1]
    # If species-specific conversion is allowed, the no-recoil rival is exactly saturated.
    raw = cfg['photon_eV']
    d = raw['D'][0][0]
    s_scale = (sum(e for e, _ in raw['S']) - d) / cfg['mass_defect_u']['S'][0]
    diagnostics = {}
    for species, lines in raw.items():
        rest = cfg['unit_eV_per_u'] * cfg['nominal_atom_mass_u'][species]
        h = [recoil(e, rest) for e, _ in lines]
        printed = cfg['comparison_only_table_VII_recoil_eV'][species]
        diagnostics[species] = {'calculated_corrections_eV': h,
                                'printed_minus_calculated_eV': [a-b for a,b in zip(printed,h)],
                                'table_VIII_minus_sum_table_VII_eV':
                                    cfg['comparison_only_table_VIII_total_eV'][species] -
                                    sum(e+c for (e,_),c in zip(lines,printed))}
    return {'nominal': nominal, 'boxes': boxes, 'released_sulfur_line_eV': measured,
            'species_specific_zero_recoil_scale_difference_ppm':
                1e6*(s_scale/nominal['0']['silicon_calibration_eV_per_u']-1),
            'comparison_after_prediction': diagnostics}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true')
    mode.add_argument('--write', action='store_true')
    options = parser.parse_args()
    output = results(json.loads((HERE/'inputs.json').read_bytes()))
    path = HERE/'results.json'
    if options.write:
        with path.open('x', encoding='utf8', newline='\n') as file:
            file.write(json.dumps(output, indent=2, allow_nan=False)+'\n')
    else:
        import math
        def check(actual, saved):
            if isinstance(actual, dict):
                assert actual.keys() == saved.keys()
                for k in actual:
                    check(actual[k], saved[k])
            elif isinstance(actual, list):
                assert len(actual) == len(saved)
                for a, b in zip(actual, saved):
                    check(a, b)
            else:
                assert math.isclose(actual, saved, rel_tol=2e-13, abs_tol=3e-8)
        check(output, json.loads(path.read_bytes()))
        print('3040 silicon transfer to raw sulfur line and recoil-strength bounds verified.')
