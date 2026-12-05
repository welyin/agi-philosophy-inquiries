"""Cross-species height transfer and a three-height, offset-free control."""
import argparse
import itertools
import json
import math
from pathlib import Path


def corners(measurements):
    return itertools.product(*[(value - spread, value + spread)
                               for value, spread in measurements])


def clean(value):
    if isinstance(value, (tuple, list)):
        return [clean(x) for x in value]
    return round(value, 10) + 0.


def run():
    c = 299792458
    nu, g = 411042129776400.15, 9.793461
    sr_chron, sr_geo = (3918.1, 2.6), (3915.88, .30)
    low_h, mid_h, high_h = (-.792, .010), (.035, .010), (1.072, .010)
    low, high = (-39.6, 7.5), (46.8, 9.0)

    def rise(frequency, gravity, clock_potential, geo_potential, hl, hh):
        return 1000 * frequency / c**2 * gravity * (hh - hl) * clock_potential / geo_potential

    central_rise = rise(nu, g, sr_chron[0], sr_geo[0], low_h[0], high_h[0])
    rises = [rise(*args) for args in corners(
        [(nu, .22), (g, .000002), sr_chron, sr_geo, low_h, high_h])]
    predicted_high = low[0] + central_rise
    measured_rise = high[0] - low[0]
    residual = measured_rise - central_rise
    no_response_offset_needed = measured_rise - low[1] - high[1]
    # Signs are kept in the physical device order 2 minus 1 even on swap.
    ca_stat_difference = math.hypot(1.7, 2.0)

    def lerp(lo, mid, hi, left, right):
        w = (mid - lo) / (hi - lo)
        return (1 - w) * left + w * right

    lo_x, m_x, hi_x = low_h[0], mid_h[0], high_h[0]
    endpoints = [-37.1, 45.5]
    middle = -2.4
    midpoint_prediction = lerp(lo_x, m_x, hi_x, *endpoints)
    w = (m_x - lo_x) / (hi_x - lo_x)
    mid_predictions = [lerp(*args) for args in corners(
        [low_h, mid_h, high_h, (endpoints[0], 9.0), (endpoints[1], 9.7)])]
    curvature_distance = (m_x - lo_x) * (hi_x - m_x)
    # For a quadratic arbitrary offset and slope drop out of the chord residual.
    def polynomial(x):
        return -7 + 11*x + 3*x*x
    check = polynomial(m_x) - lerp(lo_x, m_x, hi_x, polynomial(lo_x), polynomial(hi_x))
    assert abs(check + 3*curvature_distance) < 1e-12
    assert abs(38.1 - (-7.4) - endpoints[1]) < 1e-12
    assert abs((-49.0 + 9.4) - low[0]) < 1e-12
    assert abs((39.4 + 7.4) - high[0]) < 1e-12
    assert min(rises) < central_rise < max(rises)
    return {"Grotti_Sr_chron_over_geodesy": clean(sr_chron[0]/sr_geo[0]),
            "Ca_geometric_unit_response_mHz_per_m": clean(nu*g/c**2*1000),
            "Ca_2024_measured_rise_mHz": clean(measured_rise),
            "Sr_normalized_predicted_rise_mHz": clean(central_rise),
            "predicted_high_mHz_low_only_training": clean(predicted_high),
            "high_predicted_full_input_width_box_mHz": clean(
                [low[0]-low[1]+min(rises), low[0]+low[1]+max(rises)]),
            "actual_high_minus_prediction_mHz": clean(residual),
            "observed_minus_predicted_all_width_box_mHz": clean(
                [measured_rise-low[1]-high[1]-max(rises),
                 measured_rise+low[1]+high[1]-min(rises)]),
            "sigma_of_difference_arbitrary_total_covariance_mHz": clean(
                [abs(high[1]-low[1]), high[1]+low[1]]),
            "sigma_of_difference_if_only_stat_independent_mHz": clean(ca_stat_difference),
            "zero_spatial_response_min_unmodelled_position_change_mHz": clean(no_response_offset_needed),
            "reverse_transfer_if_only_device2_has_slope_mHz_vs_common": clean([0, -central_rise]),
            "2023_three_height_same_pair": {
                "middle_interpolation_weight": clean(w),
                "high_text_and_high_table_mHz": [45.5, 46.5],
                "middle_observed_mHz": middle,
                "middle_expected_text_table_mHz": clean(
                    [midpoint_prediction, lerp(lo_x, m_x, hi_x, endpoints[0], 46.5)]),
                "middle_minus_chord_text_mHz": clean(middle - midpoint_prediction),
                "middle_minus_chord_with_all_printed_widths_mHz": clean(
                    [middle-9.2-max(mid_predictions), middle+9.2-min(mid_predictions)]),
                "quadratic_coefficient_central_mHz_per_m2": clean(
                    (midpoint_prediction-middle)/curvature_distance)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = run()
    if check:
        assert result == json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
        print("2236 independent: Ca height reversal, covariance bounds and middle holdout verified.")
    else:
        print(json.dumps(result, indent=2))
