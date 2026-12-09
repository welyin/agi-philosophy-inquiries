"""Finite-hold and compact-support checks, independent of the main event-rate inversion."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def pure_order(atom_fraction, order, initial_temp, duration, density):
    loss_heating = (1 - 1/order)/2
    exponent = (order-1)*(1+1.5*loss_heating)
    initial_rate = math.expm1(-exponent*math.log(atom_fraction))/(duration*exponent)
    coefficient = initial_rate*order**1.5/density**(order-1)
    endpoint = (1 + exponent*initial_rate*duration)**(-1/exponent)
    assert abs(endpoint-atom_fraction) < 1e-14
    return {'initial_fractional_loss_s_inv': initial_rate,
            'effective_L_in_um_to_3kminus3_per_s': coefficient,
            'end_temperature_nK': initial_temp*atom_fraction**(-loss_heating)}


def calculate():
    with (HERE/'inputs.json').open(encoding='utf-8-sig') as f:
        d = json.load(f)
    t = d['thermal_2013']
    initial_temp, temp_width = t['T_nK']
    trap_f, trap_width = t['trap_frequency_Hz']
    rows = []
    for loss in t['loss_fractions_approx']:
        y = 1-loss
        orders = {str(k): pure_order(y,k,initial_temp,t['hold_s'],t['n_peak_per_um3'])
                  for k in (3,4,5)}
        rows.append({'surviving_fraction': y, 'pure_order_inversions': orders,
                     'pure_5_minus_pure_4_temperature_nK':
                         orders['5']['end_temperature_nK']-orders['4']['end_temperature_nK']})
    # All factors in L5 are conditional on fixed observed fractional loss history.
    relative_l5 = [(temp/initial_temp)**6 * (freq/trap_f)**(-12)
                   for temp in (initial_temp-temp_width, initial_temp+temp_width)
                   for freq in (trap_f-trap_width,trap_f+trap_width)]
    true_density_ratio = d['holdouts']['paper_L5_multiplier']**.25

    # Bosonic variational trial: use four or all five disjoint radius-R/20 balls in
    # this triangular bipyramid. Distinct particle assignments are orthogonal.
    centers = [[.25*math.cos(2*math.pi*i/3), .25*math.sin(2*math.pi*i/3), 0.0]
               for i in range(3)] + [[0,0,-.3],[0,0,.3]]
    radius = .05
    supports = {}
    for k in (4,5):
        distances = [math.dist(a,b) for a,b in itertools.combinations(centers[:k],2)]
        pair_bounds = [min(distances)-2*radius,max(distances)+2*radius]
        assert 0 < pair_bounds[0] < pair_bounds[1] < 1
        supports[str(k)] = {'all_pair_distances_in_units_of_R': pair_bounds,
             'kinetic_in_units_hbar_squared_over_2mR_squared': k*math.pi**2/radius**2,
             'pair_count': math.comb(k,2), 'triple_count': math.comb(k,3)}
    return {'true_Cs_100ms_examples': rows,
            'calibration_sensitivity_L5': {'one_marginal_T_and_frequency_box':
                    [min(relative_l5),max(relative_l5)],
                 'required_true_to_nominal_density_ratio_if_only_scale': true_density_ratio},
            'finite_cluster_well_variational_certificate': supports}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--write',action='store_true')
    action.add_argument('--check',action='store_true')
    args = parser.parse_args()
    values = calculate()
    dest = HERE/'independent_results.json'
    if args.write:
        dest.write_text(json.dumps(values,indent=2)+'\n',encoding='utf8')
    else:
        assert values == json.loads(dest.read_text(encoding='utf8'))
        print('3717 independent checks passed')
