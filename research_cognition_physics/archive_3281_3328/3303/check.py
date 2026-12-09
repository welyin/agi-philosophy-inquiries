"""Compare three published differential-gravity measurements and test transfer assumptions."""
import argparse
import json
from itertools import product
from math import isclose, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def difference(a, b):
    return [x-y for x, y in zip(a, b)]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def material_witness(core, mantle, earth, moon):
    balance = difference(core, mantle)
    astro = difference(earth, moon)
    invisible = [-balance[1], balance[0]]
    assert abs(dot(balance, invisible)) < 1e-16
    return invisible, dot(astro, invisible)


def calculate(config):
    bal, moon, star = [config[k] for k in ("balance", "lunar", "triple")]
    trial = config["test_conditions"]
    lab_c, lab_stat, lab_sys = bal["published_diluted_compositional_delta_stat_sys"]
    weak_c, weak_width = moon["earth_minus_moon_delta_and_width"]
    radio_c, radio_w = star["signed_delta_and_95_percent_halfwidth"]
    earth_gap = moon["earth_minus_moon_fractional_gravitational_binding"]
    lunar_energy = moon["reference_moon_binding_for_quadratic_witness"]
    earth_energy = lunar_energy + earth_gap
    neutron, dwarf = [star[k] for k in ("pulsar_fractional_binding_working_value",
                                         "inner_white_dwarf_fractional_binding_estimate")]
    star_gap = neutron-dwarf
    # Hard boxes here propagate the separately declared input widths, not an assigned confidence level.
    eta = (weak_c-lab_c)/earth_gap
    width_box = (weak_width+lab_stat+lab_sys)/abs(earth_gap)
    width_rss = sqrt(weak_width**2+lab_stat**2+lab_sys**2)/abs(earth_gap)
    earth_group, moon_group = bal["earth_and_moon_FeNi_group_fractions"]
    fraction = earth_group-moon_group
    lab_scale = fraction / bal["solar_acceleration_cm_s2"]
    raw_lab = bal["core_surrogate_solar_acceleration_minus_mantle_surrogate_cm_s2"]
    # A relative solar-field normalization common to both physical systems is an explicit hypothesis.
    candidate = trial["linear_candidate_eta"]
    star_from_candidate = candidate*star_gap
    assert abs(candidate-eta) < width_rss
    assert abs(star_from_candidate-radio_c) > radio_w
    blind, signal = material_witness(bal["core_surrogate_Fe_Si"],
                                      bal["mantle_surrogate_Fe_Si_for_witness"],
                                      moon["earth_Fe_Si"], moon["moon_Fe_Si"])
    boxes = trial["fraction_intervals_Fe_then_Si"]
    corners = [list(product(*boxes[k])) for k in ("core_surrogate","mantle_surrogate","earth","moon")]
    all_leaks = [material_witness(*p)[1] for p in product(*corners)]
    assert min(all_leaks) > 0
    eta_test = trial["curved_witness_eta"]
    curvature = -eta_test/(neutron+dwarf)
    weak_self = earth_gap*(eta_test+curvature*(earth_energy+lunar_energy))
    strength = -weak_self/signal
    assert abs(earth_gap*(eta_test+curvature*(earth_energy+lunar_energy))+strength*signal) < 1e-26
    assert abs(star_gap*(eta_test+curvature*(neutron+dwarf))) < 1e-19
    exact_by_mix = []
    weak_sum = earth_energy+lunar_energy
    strong_sum = neutron+dwarf
    for mixture in [-max(blind), 0.0, max(blind)]:
        fitted_curvature = -eta_test*(star_gap-mixture*earth_gap/signal)/(
            star_gap*strong_sum-mixture*earth_gap*weak_sum/signal)
        fitted_strength = -earth_gap*(eta_test+fitted_curvature*weak_sum)/signal
        assert abs(star_gap*(eta_test+fitted_curvature*strong_sum)+mixture*fitted_strength) < 1e-19
        exact_by_mix.append({"radio_Fe_Si_contrast": mixture, "quadratic_coefficient": fitted_curvature,
                             "composition_strength": fitted_strength})
    s = moon["range_response_mm_per_delta"]
    weak_normalization = radio_c/star_gap
    return {
        "reproduced_lab_scaled_central_and_stat": [v*lab_scale for v in raw_lab],
        "earth_moon_self_only_delta_after_surrogate_subtraction": weak_c-lab_c,
        "eta_from_balance_and_llr_center": eta,
        "eta_separate_input_widths_propagated_box": [eta-width_box, eta+width_box],
        "eta_rss_width_if_independent_errors": width_rss,
        "radio_holdout_center_and_95_percent_halfwidth": [radio_c, radio_w],
        "radio_predicted_by_weak_center": eta*star_gap,
        "radio_prediction_separate_width_box_halfwidth": width_box*abs(star_gap),
        "radio_prediction_rss_width_if_applicable": width_rss*abs(star_gap),
        "linear_test_candidate_eta": candidate,
        "linear_test_candidate_radio": star_from_candidate,
        "linear_test_candidate_weak_self_signal_mm": s*earth_gap*candidate,
        "linear_test_candidate_radio_with_NS_binding_varied": {
            str(x): candidate*(x-dwarf) for x in star["sensitivity_grid_pulsar_binding"]},
        "eta_range_from_radio_alone_under_common_linear_law":
            sorted([(radio_c-radio_w)/star_gap,(radio_c+radio_w)/star_gap]),
        "self_only_lunar_synodic_mm_from_radio_center_and_halfwidth":
            [s*earth_gap*weak_normalization,abs(s*earth_gap*radio_w/star_gap)],
        "material_null": {
            "invisible_Fe_Si_coefficients_times_lambda": blind,
            "lab_response_per_lambda": 0,
            "earth_minus_moon_response_per_lambda": signal,
            "response_per_lambda_at_256_reporting_box_corners": [min(all_leaks), max(all_leaks)],
            "curved_blind_linear_coefficient": eta_test,
            "curved_blind_quadratic_coefficient": curvature,
            "lambda_to_cancel_weak_self_signal": strength,
            "weak_self_before_cancellation_delta": weak_self,
            "weak_self_before_cancellation_mm": s*weak_self,
            "radio_before_curvature_delta": star_gap*eta_test,
            "max_radio_material_leak_for_any_two_mixtures": abs(strength)*max(blind),
            "exact_cancellation_for_extreme_radio_mixtures": exact_by_mix,
            "new_pure_Fe_minus_pure_Si_control_toward_Sun_predicted_delta":
                strength*(blind[0]-blind[1]),
        },
    }


def matches(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(matches(x,y) for x,y in zip(a,b))
    return isclose(a,b,rel_tol=1e-12,abs_tol=1e-28)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Verify the recorded result without rewriting")
    options = parser.parse_args()
    result = calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    out = HERE/"results.json"
    if options.check:
        assert matches(result,json.loads(out.read_text(encoding="utf-8")))
    else:
        out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    print("PASS: composed laboratory, lunar and triple-system responses, 256 corners and blind direction")
