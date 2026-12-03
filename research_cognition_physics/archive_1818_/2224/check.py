"""Recompute an optical and a nuclear holdout for two silicon crystal materials."""

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def vary(pair, sign=0, width=1):
    center, uncertainty = pair
    return center + sign*width*uncertainty


def xray(data):
    def evaluate(volume, sign=0, width=1):
        d = vary(data['W04_d220_fm'],-sign,width)*1e-15
        d *= 1 + vary(data['ideal_vs_W04_relative'],-sign,width)
        n = vary(data['enriched_2011_NA_in_1e23_per_mol'],-sign,width)*1e23
        v = vary(volume,sign,width)*1e-6
        predicted_d = (v/(math.sqrt(8)*n))**(1/3)
        ratio = v/(math.sqrt(8)*n*d**3)
        assert math.isclose((predicted_d/d)**3,ratio,rel_tol=1e-13)
        return ratio,predicted_d*1e15,d*1e15
    result = {}
    for name in ('old','reprocessed'):
        v = data['natural_volume_cm3_mol_'+name]
        ratio,predicted,observed = evaluate(v)
        result[name] = {'predicted_ideal_natural_d_fm':predicted,
                        'optical_d_after_published_defect_correction_fm':observed,
                        'log_apparent_Nnatural_over_Nenriched_ppm': 1e6*math.log(ratio),
                        'one_width_log_rectangle_ppm':[1e6*math.log(evaluate(v,s)[0]) for s in (-1,1)]}
    correction = data['natural_volume_cm3_mol_reprocessed'][0]/data['natural_volume_cm3_mol_old'][0]
    result['volume_log_revision_ppm'] = 1e6*math.log(correction)
    assert abs((correction-1) - data['calibrant_WASO17_2_relative_revision']) < 5e-9
    return result


def gamma(data, optical):
    a = data['activation']
    def predicted(concentration, sign=0, width=1):
        numerator = [a['natural_rate_per_second'],a['mass_g_enriched'],a['molar_mass_natural'],concentration]
        denominator = [a['natural_x30'],a['mass_g_natural'],a['molar_mass_enriched']]
        denominator += a['kappa_decay_flux_efficiency_selfshield_selfabs_geometry']
        return (1e-6*math.prod(vary(x,sign,width) for x in numerator)
                / math.prod(vary(x,-sign,width) for x in denominator))
    observed = a['enriched_heldout_rate_per_second']
    xr = optical['reprocessed']
    ratio = math.exp(xr['log_apparent_Nnatural_over_Nenriched_ppm']*1e-6)
    xr_bounds = [math.exp(x*1e-6) for x in xr['one_width_log_rectangle_ppm']]
    result = {'activation_inferred_x30_micromol_mol_check_only':observed[0]/predicted([1.,0.])}
    for lab, concentration in a['enriched_x30_in_micromol_per_mol'].items():
        center = predicted(concentration)
        limits = [predicted(concentration,s) for s in [-1,1]]
        limits_two = [predicted(concentration,s,2) for s in [-1,1]]
        prod = [xr_bounds[0]*vary(observed,-1)/limits[1],xr_bounds[1]*vary(observed,1)/limits[0]]
        result[lab] = {'predicted_heldout_1266keV_rate_s_inv':center,'observed_s_inv':observed[0],
                       'prediction_one_width_rectangle_s_inv':limits,
                       'prediction_two_width_rectangle_s_inv':limits_two,
                       'observed_two_width_rectangle_s_inv':[vary(observed,s,2) for s in (-1,1)],
                       'predicted_with_XRCD_ratio_if_same_response':center/ratio,
                       'shared_response_product':ratio*observed[0]/center,
                       'one_width_rectangle_shared_response_product':prod}
    assert result['NIST2014']['one_width_rectangle_shared_response_product'][0] < 1 < result['NIST2014']['one_width_rectangle_shared_response_product'][1]
    assert result['NRC2012']['prediction_two_width_rectangle_s_inv'][1] < vary(observed,-1,2)
    return result


def response(data):
    comp = data['composition']
    crystals = comp['records_molar_mass_x29_x30']
    isotope_masses = comp['m29_m30_in_u']
    weights = {name:[m*x/mol for m,x in zip(isotope_masses,(x29,x30))]
               for name,(mol,x29,x30) in crystals.items()}
    nat,avo,b = [weights[x] for x in ('WASO04_coupon','AVO28','Si28kg01a_parent')]
    big = [x-y for x,y in zip(nat,avo)]
    small = [x-y for x,y in zip(avo,b)]
    eta = comp['example_eta29_28']
    d29 = eta/(1-eta/2)
    d30 = -d29*big[0]/big[1]
    assert abs(big[0]*d29+big[1]*d30) < 1.e-20
    k = comp['per_nucleus_added_u']
    return {'mass_fraction_differences_natural_minus_AVO28':big,
            'mass_fraction_differences_AVO28_minus_01a':small,
            'two_rows_determinant':big[0]*small[1]-big[1]*small[0],
            'ratio_Gnatural_over_Gavo_minus_one_ppm_only_29':1e6*big[0]*d29/(1+avo[0]*d29),
            'log_Gnatural_over_Gavo_ppm_if_same_force_per_nucleus':1e6*(math.log1p(k/crystals['WASO04_coupon'][0])-math.log1p(k/crystals['AVO28'][0])),
            'd30_making_natural_row_blind_at_selected_d29':d30,
            'remaining_enriched_pair_difference_microgram_per_kg':1e9*(small[0]*d29+small[1]*d30)/(1+b[0]*d29+b[1]*d30)}


def rounded(node):
    if isinstance(node,dict):
        return {k:rounded(v) for k,v in node.items()}
    if isinstance(node,list):
        return [rounded(v) for v in node]
    if isinstance(node,float):
        return float(format(node,'.11g'))
    return node


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--check', action='store_true')
    args = cli.parse_args()
    data = json.loads((HERE/'inputs.json').read_bytes())
    optical = xray(data)
    results = rounded({'optical':optical,'nuclear':gamma(data,optical),'composition':response(data)})
    if args.check:
        assert results == json.loads((HERE/'results.json').read_bytes())
        print('2224 natural and enriched silicon, optical and capture holdouts PASS',hashlib.sha256(json.dumps(results,sort_keys=True).encode()).hexdigest()[:12])
    else:
        print(json.dumps(results,indent=2,sort_keys=True))
