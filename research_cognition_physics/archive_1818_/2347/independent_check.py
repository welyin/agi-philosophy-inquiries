"""Compare the lunar tide scale with independent transit timings and opposite orbital phases."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def calculate():
    unit = json.loads((HERE / 'inputs.json').read_text(encoding='utf-8'))['rate_unit_per_year']
    # Rounded nominal orbital quantities for a leading-order response estimate.
    a_m = 384400e3
    e = .0549
    mean_motion_yr = 2 * math.pi * 365.25 / 27.55455
    century_arc = 100**2 * 180 * 3600 / math.pi
    tidal_mm_yr, tidal_mm_sd = 38.08, .19
    timespan = 43
    accel_optical, err_optical = -26.0, 2.0  # arcsec/century^2
    accel_laser, err_laser = -25.82, .13
    # h and torque have independent variations. Keep da/a the same, change d(GM)/(GM).
    def response(curvature, torque):
        return torque - curvature, 2*curvature - 1.5*torque

    first = response(0.0, 0.0)
    other = response(unit, unit)
    assert math.isclose(first[0], other[0], abs_tol=1e-27)
    residual_mean_anomaly = (other[1] - first[1]) * mean_motion_yr * timespan**2 / 2
    radius_range = 2 * a_m * e * residual_mean_anomaly
    return {
        'solar_model_rate_unit_per_year': unit,
        'laser_tide_recession_mm_per_year': tidal_mm_yr,
        'range_only_mass_drift_equivalent_mm_per_year': a_m * 1000 * unit,
        'mass_drift_range_scale_as_fraction_of_tide': round(a_m*1000*unit/tidal_mm_yr,10),
        'published_tide_recession_sigma_over_range_only_drift': round(tidal_mm_sd/(a_m*1000*unit),8),
        'two_body_radius_C_minimal_tide_tuned_anomaly_signal_after43yr':
            {'delta_M_radians': round(residual_mean_anomaly,15),
             'opposite_monthly_phases_radius_difference_mm': round(radius_range*1000,8),
             'delta_n_dot_arcsec_per_century2': round(0.5*unit*mean_motion_yr*century_arc,10)},
        'measurement_inputs_acceleration_arcsec_per_century2':
            {'historical_transits_with_lunar_DeltaT': [accel_optical,err_optical],
             'laser_tide_solution': [accel_laser,err_laser]},
        'optical_minus_laser_arcsec_per_century2': round(accel_optical-accel_laser,3),
        'optical_vs_laser_one_width_rectangle': [
            round(accel_optical-err_optical-accel_laser-err_laser,3),
            round(accel_optical+err_optical-accel_laser+err_laser,3)],
        'laser_separate_ranging_scale_fit_relative_yr': [-2.8e-12,3.4e-12],
        'laser_scale_correlations_diurnal_semidiurnal': [-.03,.03],
        'historical_mean_daylength_drift_ms_per_century': [1.78,.03],
        'historical_paper_predicted_tidal_part_ms_per_century': 2.3,
        'history_centre_minus_tidal_prediction': round(1.78-2.3,2)
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--check', action='store_true')
    raw = (json.dumps(calculate(), indent=2) + '\n').encode()
    target = HERE / 'independent_results.json'
    if p.parse_args().check:
        assert target.read_bytes() == raw
    else:
        with target.open('xb') as h:
            h.write(raw)
    print('2347 independent', hashlib.sha256(raw).hexdigest()[:12])
