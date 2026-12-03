"""Pound--Rebka and Pound--Snider. Inputs are printed numbers, not points read off a plot."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def calculate(data):
    pr, ps, const = (data[k] for k in ("PR1960", "PS1965", "constants"))
    c, en = const["c"],const["E_gamma_eV"]
    full, short = ps["full"],ps["short"]
    x, xf, sf = full
    z, zs, ss = short
    r = z/x
    y_full, y_short = x*xf,z*zs
    err_full, err_short = x*sf,z*ss
    y_short_from_full = r*y_full
    delta = y_short-y_short_from_full
    sep = y_full-y_short
    geom = ps["two_way_full_length_m"]/2
    g_show = const["g_illustrative_m_s2"]
    ca = pr["first_four_days_corrected"]
    up, down = ca["up"][0],ca["down"][0]
    assert abs((up+down)/2 - ca["average"][0]) < 1e-12
    assert abs(up-down-ca["difference_up_minus_down"][0]) < 1e-12
    assert abs(sum(ps["systematic_limits"])-ps["final_after_nonlinearity"][2]) < 1e-12
    weighted = (xf/sf**2+zs/ss**2)/(1/sf**2+1/ss**2)
    stat = 1/math.sqrt(1/sf**2+1/ss**2)
    assert abs(weighted-ps["brief_before_correction"][0]) < .00008
    assert abs(weighted+ps["added_nonlinearity"]-ps["final_after_nonlinearity"][0]) < .00008
    assert abs(stat-ps["final_after_nonlinearity"][1]) < .00008
    spread = max(pr["near_foil"]["shifts"])-min(pr["near_foil"]["shifts"])
    tv = pr["two_way_prediction"]/spread
    w1,w2 = (1-tv)/2,(1+tv)/2
    def two_foil_mean(w):
        return w*max(pr["near_foil"]["shifts"])+(1-w)*min(pr["near_foil"]["shifts"])
    assert abs(two_foil_mean(w1)-two_foil_mean(w2)+pr["two_way_prediction"]) < 1e-10
    one = ps["additional_oneway"]
    added = one["expected"]
    up_signed,down_signed = -added*one["up_ratio"],added*one["down_ratio"]
    one_way = x/2
    return {
        "model_scales": {"full_height_m":geom,"approx_short_m_from_published_ratio":geom*r,
                         "illustrative_2gh_over_c2_e_minus15":2*g_show*geom/c**2*1e15,
                         "one_way_speed_micrometre_s":c*one_way*1e-9,
                         "two_way_compensating_speed_micrometre_s":c*x*1e-9,
                         "meter_speed_micrometre_s":ps["calibrating_piston_cm_s"]*1e4,
                         "one_way_line_shift_Hz":en/const["h_eVs"]*one_way*1e-15,
                         "one_way_line_shift_eV_times_1e11":en*one_way*1e-4,
                         "one_way_over_1960_measured_line_FWHM":one_way*1e-15/pr["fractional_FWHM"]},
        "1960_e_minus15":{"first_four_days_material_center":(up+down)/2,
                          "six_inch_mean_minus_tower_mean":pr["near_foil"]["published_weighted"][0]-(up+down)/2,
                          "first_four_days_up_minus_down":up-down,
                          "all_runs_ratio_from_printed_centers":-pr["all_corrected_days_difference"][0]/pr["two_way_prediction"],
                          "restricted_two_foil_TV_lower":tv,"two_foil_example_weights":[w1,w2]},
        "1965_full_to_short_before_nonlinearity_e_minus15":{
            "x_short_over_x_full":r,"full_observed":y_full,"full_stat":err_full,
            "short_observed":y_short,"short_stat":err_short,
            "predicted_short_trained_on_full":y_short_from_full,"short_minus_prediction":delta,
            "residual_stat_if_independent":math.hypot(err_short,r*err_full),
            "residual_sd_upper_all_correlations":err_short+r*err_full,
            "fixed_offset_only_model_mismatch":sep,
            "min_shift_difference_within_one_marginal_stat_width_each":sep-err_short-err_full,
            "constant_bias_in_free_slope_intercept_fit":delta/(1-r),
            "intercept_stat_if_independent":math.hypot(err_short,r*err_full)/(1-r),
            "slope_if_free_intercept":sep/(x-z),
            "one_sided_uniform_gradient_odd_systematic_threshold_K_per_m":
                 x/(abs(ps["thermometer_coefficient_e_minus15_per_K"])*2*geom)},
        "published_recombination":{"linear_weighted_ratio_rounded_inputs":weighted,
                                  "stat_rounded_inputs":stat,
                                  "after_nonlinearity_rounded_inputs":weighted+ps["added_nonlinearity"],
                                  "systematic_limit_arithmetic":sum(ps["systematic_limits"])},
        "additional_one_way_e_minus15":{"up_signed":up_signed,"down_signed":down_signed,
                                        "odd_magnitude":(down_signed-up_signed)/2,
                                        "common_lengthening_term":(down_signed+up_signed)/2,
                                        "temperature_equivalent_K":(down_signed+up_signed)/2/
                                             abs(ps["thermometer_coefficient_e_minus15_per_K"])},
    }


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,float):
        return round(x,10)
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    result=rounded(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    serialized=json.dumps(result,indent=2)+"\n"
    destination=HERE/"results.json"
    if checking:
        if result!=json.loads(destination.read_text(encoding="utf8")):
            raise SystemExit("results.json differs")
        print("2177 OK",hashlib.sha256(serialized.encode()).hexdigest()[:12])
    else:
        destination.write_text(serialized,encoding="utf8")
