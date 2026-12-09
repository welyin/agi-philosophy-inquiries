"""Independent historical-rate, propagation and no-luminosity checks for round 3731."""
import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def gaussian_combine(rows):
    weights = [1 / sigma**2 for _, sigma in rows]
    norm = sum(weights)
    return [sum(w * value for w, (value, _) in zip(weights, rows)) / norm,
            math.sqrt(1 / norm)]


def sym_error(stat_lower, stat_upper, sys_lower, sys_upper):
    return (math.hypot(stat_lower, sys_lower) + math.hypot(stat_upper, sys_upper)) / 2


def survival(s12_squared, sin2_double13, beta):
    sin13_squared = (1 - math.sqrt(1 - sin2_double13)) / 2
    cos_double12 = 1 - 2 * s12_squared
    sin_double12_squared = 1 - cos_double12**2
    v = cos_double12 - beta
    return (1 - sin13_squared)**2 * (
        1 + cos_double12 * v / math.sqrt(v*v + sin_double12_squared)
    ) / 2 + sin13_squared**2


def analyze():
    sage = (65.4, sym_error(3.0, 3.1, 2.8, 2.6))
    gallex_error = sym_error(6.0, 6.1, 4.1, 3.7)
    gno = (62.9, sym_error(5.3, 5.5, 2.5, 2.5))
    historical = gaussian_combine([sage, (73.1, gallex_error), gno])
    revised = gaussian_combine([sage, (73.4, gallex_error), gno])
    pair = gaussian_combine([sage, (67.6, math.hypot(4, 3.2))])
    table = [40.00, 1.55, 18.75, 4.17, 3.00]
    prediction = sum(table)
    assert math.isclose(prediction, 67.47)

    s12, double13 = .3036, .0851
    max_p = survival(s12, double13, 0)
    # Low octant values; the vacuum upper envelope falls with both parameters here.
    box_max_p = survival(s12-.0064, double13-.0024, 0)
    for beta in (.001, .01, .1, 1, 10):
        assert survival(s12, double13, beta) < max_p
    pp_sigma, upper_sigma = 11.58, 11.67  # units of 10^-46 cm2
    pp_flux = 5.966  # units of 10^10 / cm2 / s
    signed_radicand = (1 - 2*s12)**2 - 4*s12*(1-s12)
    assert signed_radicand < 0
    assert box_max_p * upper_sigma < 6.70

    g = .949766359  # 3728 equal local total rates
    linked = table[0] + table[1]
    es = 134
    lower, upper = math.hypot(10, 10), math.hypot(10, 6)
    compensations = {}
    for name, multiplier in (("B_over_A", g), ("uniform_0p817", .817)):
        factor = 1 + (1/multiplier - 1)*prediction/linked
        assert math.isclose(multiplier*(prediction-linked + linked*factor), prediction)
        compensations[name] = {
            "relative_pp_and_pep_factor": factor, "ES_change_if_baseline_rate_134": es*(factor-1),
            "change_over_published_ES_positive_error": es*(factor-1)/upper}

    # Only the CNO flux is replaced, keeping the preprint luminosity closure.
    # d(Phi_pp) / d(Phi_CNO) from its equation (3), in matching flux units.
    fpep = .00239
    pp_cno_derivative = -.936 / (.980 * (1 - .088 * fpep))
    cno_snu_per_e8 = (44.77 + (6.70 + fpep*109)*pp_cno_derivative) * .01
    mb_cno_in_e8 = 3.102 + 2.304 + .04699
    return {
        "Ga_data_SNU": {
            "SAGE_2009_published_three_experiment_combination": [66.1, 3.1],
            "symmetric_inverse_variance_three_2009_inputs": historical,
            "symmetric_inverse_variance_three_with_2010_GALLEX": revised,
            "two_site_2010_GALLEX_GNO_combined_then_SAGE": pair,
            "published_tableII_component_sum": prediction},
        "daytime_adiabatic_MSW_positive_density": {
            "printed_radicand_at_zero_density": signed_radicand,
            "central_vacuum_Pee_ceiling": max_p, "one_sigma_rectangle_ceiling": box_max_p,
            "Pee_required_by_published_pp_cross_section_ratio": 6.70 / pp_sigma,
            "max_pp_sigma_eff_central_1e46_cm2": max_p*pp_sigma,
            "max_pp_sigma_eff_joint_one_sigma_box_1e46_cm2": box_max_p*upper_sigma,
            "max_pp_SNU_at_stated_flux_and_central_cross_section": pp_flux*max_p*pp_sigma,
            "minimum_difference_from_40_SNU_central": 40-pp_flux*max_p*pp_sigma},
        "Borexino_direct_pp_ES_without_luminosity_local_sensitivity": {
            "measured_rate_cpd_per_100_t": [es, lower, upper],
            "pp_and_linked_pep_SNU_error_at_TableII_weights_stat_only": linked*10/es,
            "down_up_SNU_from_ES_at_table_weights": [linked*lower/es, linked*upper/es],
            "equal_Ga_solutions_at_table_weights": compensations},
        "CNO_posterior_prior_dependence": {
            "d_RGa_d_PhiCNO_per_1e8_with_luminosity_SNU": cno_snu_per_e8,
            "MB22p_model_CNO_from_composition_1e8": mb_cno_in_e8,
            "replace_only_CNO_with_MB22p_predicted_SNU_shift": (mb_cno_in_e8-6.7)*cno_snu_per_e8}}


def compare(result, stored):
    if isinstance(result, dict):
        assert result.keys() == stored.keys()
        for key in result:
            compare(result[key], stored[key])
    elif isinstance(result, list):
        assert len(result) == len(stored)
        for x, y in zip(result, stored):
            compare(x, y)
    else:
        assert math.isclose(result, stored, rel_tol=3e-12, abs_tol=1e-13), (result, stored)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    path = ROOT / "independent_results.json"
    result = analyze()
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        compare(result, json.loads(path.read_text(encoding="utf-8")))
        print("3731 historical Ga combination, MSW envelope and direct-pp sensitivity verified")
