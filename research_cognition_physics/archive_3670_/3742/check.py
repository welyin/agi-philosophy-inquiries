"""3742: reproduce isotope leave-outs, nanobeam forecasts and the local-mass counterexample."""

import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def bracket(value, width):
    return (value-width,value+width)


def range_of(values):
    points = list(values)
    return [min(points), max(points)]


def compute(inp):
    masses = inp['atomic_mass_u_as_used_in_article']
    frac, uncertainties = inp['precursor_at_percent'], inp['precursor_printed_percent_errors']
    average = [sum(x*m/100 for x,m in zip(row,masses)) for row in frac]
    # Closure removes the large common mass from abundance errors (safe even if correlated).
    widths = [sum(abs(m-masses[i])*s/100 for m,s in zip(masses,row)) for i,row in enumerate(uncertainties)]
    natural = inp['natural_mass_u_as_used_in_article']
    nu = inp['wavenumber_cm_inverse']
    substrate, wire29, wire30 = nu['substrate_natural'], nu['low_power_wire_29'], nu['low_power_wire_30']
    accuracy = inp['accuracy_per_center_cm_inverse']
    # Half a last digit on top of the reported common instrument accuracy.
    nat_box = bracket(natural, .000005)
    sub_box = bracket(substrate, accuracy+.05)
    ob29, ob30 = bracket(wire29,accuracy+.005), bracket(wire30,accuracy+.005)
    mass_boxes = [bracket(v,s) for v,s in zip(average,widths)]
    predictions = [substrate*math.sqrt(natural/m) for m in average]
    prediction_boxes = [range_of(w*math.sqrt(m0/m) for w,m0,m in itertools.product(sub_box,nat_box,box)) for box in mass_boxes]

    def two_point(w0,w1,m0,m1,m2):
        ratio = (m2-m0)/(m1-m0)
        return ((1-ratio)/w0**2+ratio/w1**2)**(-.5)

    fit30 = two_point(substrate,wire29,natural,*average[1:])
    fit_box = range_of(two_point(*args) for args in itertools.product(sub_box,ob29,nat_box,*mass_boxes[1:]))
    assert fit_box[1]<ob30[0]
    enriched30_mass_inferred = natural*(substrate/wire30)**2
    alt_spinless_fraction30 = (masses[1]-masses[0])/(masses[2]-masses[0])
    beam = {}
    for label, f in inp['device_frequencies_GHz'].items():
        pred = [f*math.sqrt(natural/m) for m in average]
        tol = inp['design_controls']['single_frequency_error_example_kHz']/(1e6*f)
        beam[label] = {'nominal_frequencies_GHz_28_29_30':pred,
                       'shift_from_assumed_natural_MHz':[(v-f)*1000 for v in pred],
                       'one_frequency_budget_relative_mass_only':2*tol,
                       'equivalent_mean_mass_budget_u':2*tol*natural,
                       'local_mass_example_effective_atom_count':inp['design_controls']['local_effective_mass_example_fg']*1e-18/(1.66053906892e-27*natural)}

    pair = []
    for degrees in inp['design_controls']['target_mode_coordinate_degrees']:
        co,si = math.cos(math.radians(degrees)),math.sin(math.radians(degrees))
        k2 = inp['design_controls']['second_to_first_frequency_ratio']**2
        a,b,d = co**2+k2*si**2, co*si*(1-k2), si**2+k2*co**2
        assert a+b>0 and d+b>0 and -b>0
        for j,m in enumerate(average):
            factor = m/natural
            modes = [(a+d-s*math.hypot(a-d,2*b))/(2*factor) for s in (1,-1)]
            assert math.isclose(modes[0],1/factor) and math.isclose(modes[1],k2/factor)
        pair.append({'theta_deg':degrees,'stiffness_entries':[a,b,d], 'positive_springs':[a+b,d+b,-b],
                     'first_mode_point1_effective_mass_in_site_mass_units':1/co**2,
                     'point1_loading_fractional_slope_per_added_site_mass':-.5*co**2})

    return {'precursor_weighted_masses_u':average,'conservative_precursor_mass_widths_u':widths,
      'Raman':{'predicted_from_natural_cm_inverse':predictions, 'prediction_boxes_printed_accuracy_and_rounding':prediction_boxes,
               'observed_boxes_29_30':[ob29,ob30], 'observed_minus_predicted_29_30_cm_inverse':[wire29-predictions[1],wire30-predictions[2]],
               'natural_29_fit_participation_central':((substrate/wire29)**2-1)/(average[1]/natural-1),
               'natural_29_fit_30_prediction_and_box':[fit30,fit_box], 'minimum_30_gap_for_two_point_fit':ob30[0]-fit_box[1],
               'K30_multiplier_needed_at_fixed_precursor_mass':(wire30/predictions[2])**2,
               'effective_30_mass_u_if_K_fixed':enriched30_mass_inferred,
               'fraction_pure28_in_pure30_needed_if_only_mass':(masses[2]-enriched30_mass_inferred)/(masses[2]-masses[0]),
               'observed_29_pump_change_cm_inverse':inp['wire_29_power_scan']['high_center_cm_inverse']-inp['wire_29_power_scan']['low_center_cm_inverse']},
      'GHz_arms_design_only':beam,'natural_to_30_gap_B_minus_A_MHz':(beam['B']['nominal_frequencies_GHz_28_29_30'][2]-beam['A']['nominal_frequencies_GHz_28_29_30'][2])*1000,
      'spinless_28_30_mixture_at_pure_29_mean_mass':{'x28':1-alt_spinless_fraction30,'x30':alt_spinless_fraction30,'x29':0},
      'isotope_isospectral_pair':pair}


def consistent(saved,value):
    if isinstance(value,dict):
        return saved.keys()==value.keys() and all(consistent(saved[k],v) for k,v in value.items())
    if isinstance(value,(tuple,list)):
        return len(saved)==len(value) and all(consistent(x,y) for x,y in zip(saved,value))
    return math.isclose(saved,value,rel_tol=3e-13,abs_tol=1e-14)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    result = compute(json.loads((HERE/'inputs.json').read_text(encoding='utf-8')))
    path = HERE/'results.json'
    if parser.parse_args().check:
        if not consistent(json.loads(path.read_text(encoding='utf-8')),result):
            raise SystemExit('3742 mismatch')
        print('3742 OK')
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
