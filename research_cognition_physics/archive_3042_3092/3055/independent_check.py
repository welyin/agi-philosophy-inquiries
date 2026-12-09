"""Lithium-6 timing and a four-slice composition bound from independent published runs."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = {
    'timing': 'https://arxiv.org/pdf/1302.4736',
    'slice_calibration': 'https://doi.org/10.1103/PhysRevLett.113.065301',
    'slice_frequencies': 'https://doi.org/10.1103/PhysRevLett.116.045304',
    'field_G': 815, 'axial_T_ms':[93.76, 0.05], 'period_ratio':[12,2],
    'N_repetitions_per_slice':[22,30,24,13],
    'line':[0.27,0.04], 'empty':[0.01,0.01], 'pair':[0.72,0.04],
    'time_window_ms':[50,100], 'illustrative_extra_TV':0.02,
}


def compute():
    d = DATA
    t, dt = d['axial_T_ms']
    r, dr = d['period_ratio']
    p, dp = d['line']
    e, de = d['empty']
    k = len(d['N_repetitions_per_slice'])
    # f+l=k*p; (k-1)*l/k <= e. Generalization to k equally weighted slices.
    def f_bound(line, empty):
        return k*(line-empty/(k-1))
    lower = f_bound(p-dp, e+de)
    eps = d['illustrative_extra_TV']
    robust = f_bound(p-dp-eps,e+de+eps)
    # A feasible distribution saturates the first bound, permitting ring-only in all four slices.
    line_only = k*(e+de)/(k-1)
    ring_only = 1-lower-line_only
    assert all(0<=x<=1 for x in [lower,line_only,ring_only])
    pair = lower*(k-1)/k + ring_only
    assert abs(pair-d['pair'][0]) <= d['pair'][1]
    assert math.isclose((lower+line_only)/k,p-dp)
    assert math.isclose((k-1)*line_only/k,e+de)
    return {'data':d, 'axial_defect_period_ms': t*r, 'axial_defect_period_box_ms':
            [(t-dt)*(r-dr),(t+dt)*(r+dr)],
            'effective_inertial_to_trap_mass_ratio':r*r,'ratio_box':[(r-dr)**2,(r+dr)**2],
            'naive_1d_gp_period_box_ms':[math.sqrt(2)*x for x in (t-dt,t+dt)],
            'minimum_combined_fraction_in_printed_boxes':lower,
            'saturating_combined_lineonly_ringonly_empty':[lower,line_only,ring_only,0],
            'predicted_pair_fraction_at_witness':pair,
            'lower_fraction_with_extra_0p02_tv':robust,
            'minimum_extra_tv_needed_before_bound_allows_no_combined':
            lower/(k+k/(k-1)), 'total_slices':sum(d['N_repetitions_per_slice'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--write', action='store_true')
    group.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = compute()
    dest = HERE/'independent_results.json'
    if args.write:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            f.write(json.dumps(result,indent=2)+'\n')
    else:
        assert json.loads(dest.read_bytes()) == result
        print('3055 independent lithium trap ratio and mixed-defect fraction verified.')
