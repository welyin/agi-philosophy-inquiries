"""Recheck a separately recorded density scale and the zero-modulation hold port."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def triple_diagnostics(rows):
    tests = []
    for (t0,x0,s0), (t1,x1,s1), (t2,x2,s2) in itertools.combinations(rows,3):
        q = (t1-t0)/(t2-t0)
        offset = x1 - ((1-q)*x0 + q*x2)
        radius = s1 + (1-q)*s0 + q*s2
        acc = 2*max(0,abs(offset)-2*radius)/((t1-t0)*(t2-t1))
        tests.append({'t_ms': [t0,t1,t2], 'offset_um': offset, 'box_cost_um': radius,
                      'minimum_width_multiplier': abs(offset)/radius,
                      'two_widths_curvature_lower_bound_mm_per_s2': 1000*acc})
    return tests


def calculate():
    with (HERE.parent/'3718'/'inputs.json').open(encoding='utf-8-sig') as f:
        source = json.load(f)
    controls = source['controls']
    assert controls['final_a0']['black'] == 0
    stop = controls['ramp_ms']
    rows = [[r[0],r[-2],r[-1]] for r in source['rows']['Fig4c'] if r[0]>=stop and r[-2] is not None]
    # Black is the last of four drive columns. No estimate is made for the empty 198 ms cell.
    tests = triple_diagnostics(rows)
    worst = max(tests,key=lambda s:s['minimum_width_multiplier'])
    curvature = max(tests,key=lambda s:s['two_widths_curvature_lower_bound_mm_per_s2'])
    interior = max(triple_diagnostics(rows[1:]),key=lambda s:s['minimum_width_multiplier'])

    # Independently convert the Fig.4 field-calibration density and the static threshold.
    planck = 6.62607015e-34
    atomic_mass_unit = 1.66053906660e-27
    cs_mass = 132.905451961*atomic_mass_unit
    bohr = 5.29177210903e-11
    density = 2.8e19  # m^-3; supplementary text uses cm^-3.
    strength_hz_per_bohr = planck*bohr*density/(math.pi*cs_mass)
    energy0 = controls['initial_a0']*strength_hz_per_bohr
    critical = {str(e): e/strength_hz_per_bohr for e in (21.5,22.0,23.0,24.0)}
    ramp_rate = (45-controls['initial_a0'])/(stop/1000)
    crossings = [(a-controls['initial_a0'])/ramp_rate*1000 for a in critical.values()]

    # A 1% compensated density oscillation sampled every 33 ms is exactly invisible
    # at the sampling instants, yet changes the field term a_ac * partial_t n.
    relative_density_rate_at_frames = .01*2*math.pi/.033
    return {'zero_modulation_hold': {'source_rows_ms_um_um': rows, 'all_triples': tests,
                'minimum_width_multiplier_all':worst['minimum_width_multiplier'],
                'minimum_width_multiplier_omitting_ramp_endpoint':interior['minimum_width_multiplier'],
                'largest_curvature_lower_bound_at_two_widths_mm_per_s2':curvature['two_widths_curvature_lower_bound_mm_per_s2']},
            'nominal_density_from_same_experiment': {'density_cm_minus3':density/1e6,
                'g_ac_times_n_over_h_Hz_for_a0_15':energy0,
                'a_ac_threshold_in_Bohr_radii_by_epsilon_over_h_Hz':critical,
                'conditional_crossing_ms_in_15_to_45_ramp_for_these_four_epsilons':crossings},
            'sampled_density_counterexample':{'period_ms':33,'fractional_modulation':.01,
                'density_rate_over_nominal_per_s_at_frames':relative_density_rate_at_frames,
                'equivalent_a0_per_s_at_a_ac_15_30_45':[v*relative_density_rate_at_frames for v in (15,30,45)]}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write',action='store_true')
    mode.add_argument('--check',action='store_true')
    arguments = parser.parse_args()
    results = calculate()
    file = HERE/'independent_results.json'
    if arguments.write:
        file.write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')
    else:
        assert results == json.loads(file.read_text(encoding='utf8'))
        print('3719 independent checks passed')
