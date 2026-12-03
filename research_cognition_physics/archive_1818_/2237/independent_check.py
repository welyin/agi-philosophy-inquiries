"""Hornberg spatial cross-check; all accelerations in SI except labelled outputs."""
import argparse
import json
from math import pi, sqrt
from pathlib import Path


def run():
    grav, light = 6.67430e-11, 299792458
    rho, volume, distance, baseline = 1010., 4.4e6, 500., 60.
    mass = rho * volume
    remote = grav * mass / distance**2
    gradient_pair = 2 * grav * mass * baseline / distance**3
    below, above, width = 1.0025, 1.0021, .004
    field_scale = 9.81 * 625 / light**2
    # The 15-m case uses rounded source calculations in sec. 4; it is not a raw datum.
    assert 1001.265 - 419 > distance
    assert sqrt((1052.15-1001.265)**2+12**2+4**2) < baseline
    assert 1e9 * gradient_pair < 300
    def min_local_mass(verified_signal):
        local = max(0., verified_signal * 1e-9 - 2 * remote)
        a = 5 * local / (4 * pi * grav * rho)
        return 4 * pi * rho * a**3 / 15
    interval = [(above-width)/(below+width)-1, (above+width)/(below-width)-1]
    assert interval[0] < 0 < interval[1]
    assert min_local_mass(4000) > 0
    return {
        'round': 2237,
        'source': 'Mueller et al. 1990, Sects 3-7, Eqs 8-10; Schluchseewerk Wehr technical sheet',
        'above_data_fraction_of_below_about': .11,
        'observed_water_regression_factors_below_above_difference': [below, above, 1.0022],
        'above_vs_below_relative_difference': round(above/below-1,11),
        'outer_box_for_ratio_minus_one': [round(v,10) for v in interval],
        'typical_15m_reference_model_microgal_below_above': [450, -550],
        'illustrative_above_prediction_then_published_fit_times_same_model_microgal':
            [round(-550*below,5), round(-550*above,5)],
        'maximum_transferred_mass_assuming_density_cap_kg': mass,
        'far_one_signed_acceleration_ceiling_nm_s2': round(1e9*remote,6),
        'far_one_signed_station_difference_ceiling_nm_s2': round(1e9*gradient_pair,6),
        'both_ends_far_abs_single_station_and_spatial_difference_ceilings_nm_s2':
            [round(2e9*remote,6), round(2e9*gradient_pair,6)],
        'conditional_on_verified_4000_nm_s2_at_one_probe': {
            'some_moved_water_within_m': round(sqrt(2*grav*mass/4e-6),5),
            'minimum_local_water_mass_kg': round(min_local_mass(4000),3)},
        'potential_energy_per_moved_rest_energy': round(field_scale,20),
        'nominal_full_transfer_kg_and_joule_and_mass_equivalent_kg':
            [4.4e9, 4.4e9*9.81*625, round(4.4e9*field_scale,10)]}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    if parser.parse_args().check:
        assert run() == json.loads(Path(__file__).with_name('independent_results.json').read_bytes())
        print('2237 Hornberg source, spatial holdout and location bounds verified')
    else:
        print(json.dumps(run(), indent=2, ensure_ascii=True))
