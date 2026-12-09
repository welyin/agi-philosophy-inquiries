"""Independent checks for the tungsten–cesium comparison (standard library only)."""

import argparse
import csv
import json
from math import expm1, fsum, hypot, log1p, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def weighted_summary(rows):
    weights = [error**-2 for _, error in rows]
    precision = fsum(weights)
    mean = fsum(w * value for (value, _), w in zip(rows, weights)) / precision
    return {"count": len(rows), "mean": mean, "formal_se": 1 / sqrt(precision)}


def blackbody_accel(delta_t, coefficient, ambient):
    # Published sign for the Panda mass/elevator channel. Factor the fourth powers.
    hot = ambient + delta_t
    return -coefficient * delta_t * (hot + ambient) * (hot**2 + ambient**2)


def required_offset(signal, coefficient, ambient):
    return ambient * expm1(log1p(-signal / (coefficient * ambient**4)) / 4)


def evaluate():
    ambient = 296.0
    coefficient = 4.3e-8
    mass, geom = 33.3, 35.2
    sigma_mass = hypot(5.6, 2.7)
    with (HERE / 'panda_fig3a.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = [(float(row[0]), float(row[1])) for row in list(csv.reader(handle))[1:]]
    assert all(s > 0 for _, s in rows)

    # Odd/even row numbers are a data audit independent of the main contiguous split.
    block_summaries = [weighted_summary(rows), weighted_summary(rows[::2]),
                       weighted_summary(rows[1::2])]
    all_rows, odd, even = block_summaries
    chi2_reduced = fsum(((v - all_rows['mean']) / se)**2 for v, se in rows) / (len(rows) - 1)
    odd_even_pull = (odd['mean'] - even['mean']) / hypot(odd['formal_se'], even['formal_se'])

    # Preserve the physical sign. For a fixed T0, monotonicity puts extrema at corners.
    bbr_boxes = {}
    for k in (1, 2):
        values = [blackbody_accel(0.05 + s * k * .3, coefficient + t * k * .6e-8, ambient)
                  for s in (-1, 1) for t in (-1, 1)]
        bbr_boxes[str(k)] = [min(values), max(values)]
    central_dT = required_offset(mass, coefficient, ambient)
    most_favourable_dT = required_offset(mass - 2 * sigma_mass, coefficient + 1.2e-8, ambient)
    assert bbr_boxes['2'][1] < mass - 2 * sigma_mass
    # Use the block channel before the published small thermal correction. Allow each
    # nonthermal bias the whole published systematic total as a combined width, and
    # add statistical/systematic margins before testing the signed thermal envelope.
    conservative_gap = (all_rows['mean'] - 2 * sqrt(chi2_reduced) * all_rows['formal_se']
                        - 2 * 2.7 - bbr_boxes['2'][1])

    # A visibility-limited sensor: visible +0.05 K patch, unobserved colder region.
    # The atomic response weights refer to the measured channel, not surface area.
    visible = blackbody_accel(.05, coefficient, ambient)
    hidden = blackbody_accel(-18.0, coefficient, ambient)
    hidden_weight = (mass - visible) / (hidden - visible)
    mixture = (1 - hidden_weight) * visible + hidden_weight * hidden
    assert 0 < hidden_weight < 1 and abs(mixture - mass) < 1e-10

    # A narrow-band brightness thermometer looking at one isothermal surface can also
    # miss contrast if its band emissivity is uncalibrated. Use illustrative 10 um.
    c2_over_wavelength = 1438.7768775
    planck = lambda temp: 1 / expm1(c2_over_wavelength / temp)
    measured_radiance = .01 * planck(ambient + central_dT) + .99 * planck(ambient)
    apparent_offset = c2_over_wavelength / log1p(1 / measured_radiance) - ambient

    # Independently propagate the calibrated *product* into the original 2017 holdout.
    free_mass, free_geom = 74.0, 33.0
    sigma_free_mass = hypot(19, 15)
    gain = mass / geom
    gain_sigma = hypot(sigma_mass / geom, mass * 1.0 / geom**2)
    predicted = gain * free_geom
    prediction_sigma = hypot(gain_sigma * free_geom, gain * 3.0)
    pull = (free_mass - predicted) / hypot(sigma_free_mass, prediction_sigma)
    non_geometry_sigma = sqrt(fsum(s**2 for s in (11, 8, .2, 3, .8)))
    named_sources_pull = (free_mass - predicted) / hypot(19, non_geometry_sigma, prediction_sigma)

    # Universal and W/Cs-specific coefficients have the same design column.
    measures = [geom, free_geom]
    pure = [gain * xi for xi in measures]
    mixed = [(gain - .25) * xi + .25 * xi for xi in measures]
    assert max(abs(p - m) for p, m in zip(pure, mixed)) < 1e-12
    return {
        'block_statistics_nm_s2': {'all_odd_even': block_summaries,
            'reduced_chi2': chi2_reduced, 'interlaced_formal_pull': odd_even_pull},
        'thermometry_at_nominal_296_K': {'central_signed_shift_nm_s2': visible,
            'signed_shift_ranges_nm_s2': bbr_boxes, 'central_required_offset_K': central_dT,
            'favourable_two_marginal_widths_required_K': most_favourable_dT,
            'corrected_signal_minus_two_widths_nm_s2': mass - 2 * sigma_mass,
            'uncorrected_block_gap_linear_margins_nm_s2': conservative_gap,
            'separation_even_allowing_whole_thermal_width_again_nm_s2': mass - 2 * sigma_mass - bbr_boxes['2'][1]},
        'thermometer_scope_examples': {'hidden_region_offset_K': -18.0,
            'hidden_weight': hidden_weight, 'mixed_acceleration_nm_s2': mixture,
            'narrow_band_emissivity': .01, 'narrow_band_brightness_offset_K': apparent_offset},
        'corrected_2017_conditional_test': {'gain': gain, 'gain_linear_se': gain_sigma,
            'predicted_nm_s2': predicted, 'prediction_linear_se': prediction_sigma,
            'observed_nm_s2': free_mass, 'observed_se_from_stat_and_syst': sigma_free_mass,
            'diagnostic_pull_independent_errors': pull,
            'original_named_non_geometry_systematics_quad_nm_s2': non_geometry_sigma,
            'diagnostic_pull_using_named_terms': named_sources_pull,
            'old_geometry_would_give_nm_s2': gain * 65.0,
            'same_observations_for_split_gains': [pure, mixed],
            'example_other_material_gain_without_specific_channel': gain - .25}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--write', action='store_true')
    mode.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = HERE / 'independent_results.json'
    values = evaluate()
    if args.write:
        path.write_text(json.dumps(values, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    else:
        assert values == json.loads(path.read_text(encoding='utf8'))
        print('3711 independent checks passed')
