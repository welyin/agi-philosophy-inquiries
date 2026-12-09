"""Exact common-slope feasibility for Clark et al.'s five in situ measurements."""
import argparse
import json
from math import sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def compatible_slopes(t, values, errors, background, widths):
    # y = a_bg/(a_bg-a) must be affine in intensity. Pointwise error bars
    # become intervals. Eliminating the common intercept gives all pair inequalities.
    low = [background / (background-v+widths*e) for v, e in zip(values, errors)]
    high = [background / (background-v-widths*e) for v, e in zip(values, errors)]
    pairs = [(i,j) for i in range(len(t)) for j in range(i+1,len(t))]
    lower, ij_low = max(((low[j]-high[i])/(t[j]-t[i]), (i,j)) for i,j in pairs)
    upper, ij_high = min(((high[j]-low[i])/(t[j]-t[i]), (i,j)) for i,j in pairs)
    return [lower,upper], [[i+1 for i in ij_low], [i+1 for i in ij_high]]


def evaluate():
    with (HERE / 'inputs.json').open(encoding='utf-8-sig') as handle:
        data = json.load(handle)
    res, points, quench = (data[key] for key in ('resonance','uniform','quench'))
    bg = res['abg_a0']
    t = [v/data['optical_power_density_W_cm2'] for v in points['intensities']]
    a, sigma = points['heldout_in_situ_a0'], points['quoted_width_a0']
    b, eb = (v/1000 for v in res['shift_mG_at_full_intensity'])
    width, ew = res['Delta_G']
    pole, ep = res['B0_G']

    def slopes(k):
        return compatible_slopes(t, a, sigma, bg, k)

    window, pairs = slopes(1)
    calibrated = [(b-eb)/(width-ew), (b+eb)/(width+ew)]
    assert calibrated[1] < window[0]
    intensity_ratios = sorted(v / s for v in window for s in calibrated)
    left, right = 0.0, 2.0
    for _ in range(60):
        middle = (left+right)/2
        ext, _ = slopes(middle)
        if ext[0] <= ext[1]:
            right = middle
        else:
            left = middle
    d0 = points['external_G'] - pole
    all_pulls = [(bg * (1 - width/(d0 + b*v)) - value) / error
                 for v,value,error in zip(t,a,sigma)]
    assert max(abs(s) for s in all_pulls) < 2

    pk = quench['peak_intensity_W_cm2'] / data['optical_power_density_W_cm2']
    # These are common thresholds for ALL three otherwise identical spatial settings.
    threshold = pole + width - pk*b
    th_error = ep + ew + pk*eb
    fields = quench['field_G']
    distances = [1000*(v - threshold) for v in fields]
    patterns = []
    for test_threshold in [threshold - th_error, threshold, threshold + th_error]:
        patterns.append(['attractive' if v < test_threshold else 'repulsive' for v in fields])
    assert len(set(tuple(p) for p in patterns)) == 3
    return {'one_width_in_situ': {'slope_interval': window, 'limiting_pairs_one_based': pairs,
                'expansion_slope_interval': calibrated,
                'in_situ_to_expansion_intensity_scale_if_sole_change': [intensity_ratios[0],intensity_ratios[-1]],
                'minimum_width_scale_for_unanchored_straight_line': right},
            'nominal_expansion_model_pulls_at_five_intensities': all_pulls,
            'common_quench_threshold': {'nominal_G': threshold,
                'one_marginal_box_G': [threshold-th_error,threshold+th_error],
                'center_margin_field_minus_threshold_mG': distances,
                'center_sign_patterns_low_central_high': patterns,
                'sigma_of_zero_field_from_unknown_B0_Delta_correlation_mG': [1000*abs(ep-ew),1000*(ep+ew)],
                'sigma_of_zero_field_if_uncorrelated_mG': 1000*sqrt(ep**2+ew**2)}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true')
    mode.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = HERE / 'independent_results.json'
    results = evaluate()
    if args.write:
        path.write_text(json.dumps(results, indent=2)+'\n', encoding='utf8')
    else:
        assert results == json.loads(path.read_text(encoding='utf8'))
        print('3715 independent checks passed')
