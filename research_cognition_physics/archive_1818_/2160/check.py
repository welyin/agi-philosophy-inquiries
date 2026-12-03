"""Hamel cascade: one physical parent, a public sign, and a cross-run constraint."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def project(ket):
    return np.outer(ket, ket.conjugate())


def check_effects(f_minus, f_plus):
    ghz_minus = np.zeros(8)
    ghz_minus[[0, 7]] = [1, -1]
    ghz_minus /= np.sqrt(2)
    ghz_plus = ghz_minus.copy()
    ghz_plus[-1] *= -1
    good = project(ghz_minus) + project(ghz_plus)
    effect = np.zeros((8, 8))
    for sign in (1, -1):
        herald = np.array([1, sign]) / np.sqrt(2)
        # remaining order is original partner R and different daughter B
        target = np.diag([1, -sign]) / np.sqrt(2)
        joint = np.einsum('rb,a->rab', target, herald).ravel()
        effect += project(joint)
    extra = effect - project(ghz_minus)
    assert np.allclose(extra @ extra, extra) and np.isclose(np.trace(extra), 1)
    assert np.allclose(extra @ good, 0)
    # Sharpness given the two printed GHZ overlaps: place all remaining mass in/out of extra.
    base = f_minus * project(ghz_minus) + f_plus * project(ghz_plus)
    left = 1 - f_minus - f_plus
    outside = np.eye(8) - good - extra
    for tail, expected in ((extra, 1-f_plus), (outside/5, f_minus)):
        density = base + left*tail
        assert np.isclose(np.trace(effect @ density), expected)


def run():
    data = json.loads((HERE/'inputs.json').read_text(encoding='utf8'))
    tom = data['tomography_minus']
    plus = data['herald_bell_plus_phase_separate_run']
    variable = data['variable_basis_minus_phase_figure6']['corrected_fidelity_per_sign']
    fm, fp = tom['F_minus'], tom['F_plus']
    check_effects(fm, fp)
    d, a_fidelity = variable
    optimal_d_probability = d/(d+a_fidelity)
    d_fidelity_sum_bound = (d+a_fidelity)/2
    # Flag basis D,A, then correct/wrong Bell target within each of its two rails.
    probe = np.sqrt([optimal_d_probability*d, optimal_d_probability*(1-d),
                     (1-optimal_d_probability)*a_fidelity, (1-optimal_d_probability)*(1-a_fidelity)])
    ghz_in_flag_basis = np.array([1,0,1,0])/np.sqrt(2)
    assert np.isclose(abs(ghz_in_flag_basis @ probe)**2, d_fidelity_sum_bound)
    population = fm + fp
    visibility = (fm-fp) / population
    # Helstrom bound with unequal branch priors; equality can be attained with pure environments.
    a = np.array([1., 0.]) / np.sqrt(2)
    b = np.array([visibility, math.sqrt(1-visibility**2)]) / np.sqrt(2)
    trace_norm = sum(abs(np.linalg.eigvalsh(project(a)-project(b))))
    assert np.isclose(trace_norm, math.sqrt(1 - visibility**2))
    chsh = [
        np.dot(plus['CHSH_terms_D'], [1,-1,1,1]),
        np.dot(plus['CHSH_terms_A'], [1,-1,-1,-1])
    ]
    for value, (printed, _) in zip(chsh, plus['published_CHSH_and_standard_errors']):
        assert abs(value-printed) <= .02000001  # four correlations rounded to 0.01
    wavelength = data['wavelengths_nm']
    equivalent_pump = 1/(1/wavelength['daughter_A'] + 1/wavelength['daughter_B'])
    rounding = data['last_digit_half_width']
    return {
        'target_polarization_subspace_population':round(population, 6),
        'lower_normalized_two_path_coherence':round(visibility, 8),
        'upper_environment_path_guess_conditioned_on_matching_polarizations':round((1+trace_norm)/2, 8),
        'minus_run_predicted_all_sign_corrected_Bell_interval': [fm,round(1-fp, 6)],
        'other_minus_run_corrected_Bell_convex_range': [min(variable), max(variable)],
        'minimum_central_probability_mismatch_if_same_state_and_instrument':round(fm-max(variable),6),
        'minimum_mismatch_allowing_only_last_printed_digit_rounding':round(fm-max(variable)-2*rounding,6),
        'sharp_GHZ_ceiling_from_two_conditional_Bell_fidelities':round(d_fidelity_sum_bound,6),
        'minimum_GHZ_central_value_gap':round(fm-d_fidelity_sum_bound,6),
        'minimum_GHZ_gap_allowing_only_last_printed_digit_rounding':round(fm-d_fidelity_sum_bound-2*rounding,6),
        'separate_plus_run_CHSH_rebuilt_from_rounded_terms': [round(float(x),2) for x in chsh],
        'plus_run_detected_pairs_per_hour_from_triplets':round(plus['triples']/plus['hours'],6),
        'minus_run_detected_triplets_per_minute':round(tom['triples']/(60*tom['hours']),6),
        'effective_pump_nm_from_rounded_output_centres':round(equivalent_pump,6),
        'relative_frequency_sum_difference_from_rounded_centres':round(wavelength['incoming']/equivalent_pump-1,9)
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    result = run()
    if args.check:
        assert result == json.loads((HERE/'results.json').read_text(encoding='utf8'))
        print('original partner, two daughters, conditional path information and cross-run test verified')
    else:
        print(json.dumps(result, indent=2))
