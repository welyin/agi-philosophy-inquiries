"""Geodesy and hydrogen training to a strontium holdout, no network or fitting."""
import argparse
import itertools
import json
import math
from datetime import date, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ends(measurement, widths):
    x, dx = measurement
    return [x - widths * dx, x + widths * dx]


def span(values):
    vals = list(values)
    return [min(vals), max(vals)]


def calculate(data):
    t, gal = data["tokyo"], data["galileo"]
    h, dh = t["laser_height_m"]
    g, dg = t["mean_effective_gravity_m_s2"]
    c = data["c_m_s"]
    predicted_geo, geo_err = t["geodetic_fraction"]
    sr, dsr = t["tower_measured_fraction"]
    h_alpha, h_alpha_err = gal["delva_potential_alpha"]
    q = data["box_reported_widths"]
    extra = data["extra_surface_clock_gradient"]
    rot = data["rotation_upper_model"]
    fmax = 1 + rot["omega_rad_s"]**2 * rot["radius_including_tower_m"] / rot["effective_g_lower_m_s2"]
    f_bounds = [1.0, fmax]
    geo_box = ends(t["geodetic_fraction"], q)
    sr_box = ends(t["tower_measured_fraction"], q)
    h_box = ends(gal["delva_potential_alpha"], q)
    cases = list(itertools.product(geo_box, h_box, f_bounds))
    shared_box = span(G * (1 + f*a) for G, a, f in cases)
    extra_box = span(G * (1 + f*(a+extra)) for G, a, f in cases)
    allowed = span((y / G - 1) / f - a for G, a, f in cases for y in sr_box)
    nominal = predicted_geo * (1 + h_alpha)
    pred_unc = math.hypot((1 + h_alpha)*geo_err, predicted_geo*h_alpha_err)
    obs_residual = sr - nominal
    sr_est = sr / predicted_geo - 1
    sr_factor_unc = math.hypot(dsr / predicted_geo, sr*geo_err/predicted_geo**2)
    published_sr, published_unc = t["reported_effective_alpha"]
    reconstructed_geo = h*g / c**2 * 1e18
    earlier = [(old-h)*g/c**2*1e18 for old in t["earlier_laser_heights_m"]]
    assert abs(reconstructed_geo - predicted_geo) < .08
    assert extra_box[0] > sr_box[1] and shared_box[0] <= sr <= shared_box[1]
    assert max(allowed) < extra and min(allowed) < 0
    assert sum(gal["usable_satellite_days"]) == 1008
    assert h < data["surface_support_relative_altitude_m"][0]
    return {
        "fractions_in_1e_minus18": {
            "geodesy_from_rounded_raw_numbers": reconstructed_geo,
            "raw_geodesy_uncertainty_quadrature": math.hypot(g*dh, h*dg)/c**2*1e18,
            "common_prediction_f_1": nominal, "prediction_uncertainty_f_1": pred_unc,
            "common_prediction_central_range_rotation": span(predicted_geo*(1+f*h_alpha) for f in f_bounds),
            "observed_minus_predicted_f_1": obs_residual,
            "residual_quadrature_uncertainty": math.hypot(dsr, pred_unc),
            "old_survey_substitution_shift": earlier,
            "common_prediction_2width_input_box": shared_box, "clock_2width_box": sr_box,
            "surface_competitor_2width_prediction_box": extra_box,
            "competitor_minimum_disagreement": extra_box[0]-sr_box[1]},
        "gain_ns_per_day_at_tower": {
            "predicted": nominal*86400e-9, "observed": sr*86400e-9,
            "observed_uncertainty": dsr*86400e-9},
        "alpha": {
            "sr_effective_from_table": sr_est, "sr_table_quadrature_uncertainty": sr_factor_unc,
            "published_sr_minus_h_effective_convention": published_sr-h_alpha,
            "published_difference_quadrature_uncertainty": math.hypot(published_unc,h_alpha_err),
            "surface_plus_material_difference_2width_box": allowed,
            "terrestrial_gravitational_to_effective_fraction": f_bounds},
        "tower_clock_dates": [(date(1858,11,17)+timedelta(days=x)).isoformat() for x in t["clock_tower_mjd"]]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--check", action="store_true")
    choice.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    target = HERE/"results.json"
    if args.write:
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    elif json.loads(target.read_text(encoding="utf-8")) != result:
        raise SystemExit("Results differ from recomputation")
    print("3007: independent survey, cross-clock prediction, support and uncertainty checks passed")
