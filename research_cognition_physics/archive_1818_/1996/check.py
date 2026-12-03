"""Lead-source thermal scale and an independently held-out radial measurement."""
import argparse
import hashlib
import json
from decimal import Decimal, getcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
getcontext().prec = 60
D = Decimal


def specific_enthalpy(cold_C, hot_C, data):
    (t0, c0), (join, c1) = data["low_JANAF_Cp_J_mol_K"]
    a, b, c, d, e = data["shomate_A_to_E"]
    cold = cold_C + D("273.15")
    hot = hot_C + D("273.15")
    assert t0 <= cold < hot <= D("600.6") and join <= hot

    def shomate_primitive(temp):
        t = temp / 1000
        return 1000 * (a*t + b*t**2/2 + c*t**3/3 + d*t**4/4 - e/t)

    low_length = max(D(0), join - cold)
    high = shomate_primitive(hot) - shomate_primitive(max(join, cold))
    low = low_length * (c1 - (c1-c0)*low_length/(2*(join-t0)))
    molar_mass = data["kg_per_mol"]
    return [(high + lo)/molar_mass for lo in (low, low_length*c0, low_length*c1)]


def run(data):
    h = data["historical"]
    chem = data["thermochemistry"]
    grav = h["range_mm"]
    span = h["quoted_temperature_span_K"]
    bound = h["reported_upper_scale_per_K"]*span
    mass = h["balls"] * h["individual_lead_ball_lb_nominal"] * h["kg_per_lb"]
    c2 = chem["speed_of_light_m_s"]**2
    cases = {}
    for name, (lo, hi) in chem["cases_C"].items():
        specific, floor, ceiling = specific_enthalpy(lo, hi, chem)
        assert floor <= specific <= ceiling
        fraction = specific/c2
        cases[name] = {
            "specific_enthalpy_J_kg": specific,
            "only_lower_temperature_interpolation_bracket_J_kg": [floor, ceiling],
            "enthalpy_two_nominal_balls_J": mass*specific,
            "mass_equivalent_two_nominal_balls_kg": mass*fraction,
            "rest_energy_fraction_assuming_enthalpy_stored": fraction,
            "deflection_if_standard_mass_response_mm": grav*fraction
        }
    fraction = cases["illustrative_200_K_window"]["rest_energy_fraction_assuming_enthalpy_stored"]
    old_est = h["earlier_provisional_response_per_K"]*span
    actual = h["hot_minus_cold_mm"]/grav
    rr = data["prospective_geometry"]
    near, far, third = (rr[k] for k in ("r_near_m", "r_far_m", "r_test_m"))
    observed = 1 + actual
    displacement = near*(1/observed.sqrt() - 1)
    radii = [near, far, third]
    translation = [(r/(r+displacement))**2 for r in radii]
    translated_z = [1/y.sqrt() for y in translation]
    x1, x2, x3 = [1/r for r in radii]
    w = (x3 - x2)/(x1-x2)
    z1, z2, z3 = translated_z
    slope = (z1-z2)/(x1-x2)
    intercept = z2-x2*slope
    gain = (x1+x2)/(x1-x2)
    close = D("1e-53")
    assert abs(translation[0] - observed) < close
    assert abs(w*z1+(1-w)*z2-z3) < close
    assert abs(slope/intercept - displacement) < close and abs(intercept-1) < close
    # Coherent rescaling of hot distances, displacement and gravity leaves all ratios equal.
    rescale = rr["scale_competitor"]
    for r, y in zip(radii, translation):
        assert abs(rescale**2*(r/(rescale*(r+displacement)))**2-y) < close
    return {
        "historical": {
            "reported_relative_hot_minus_cold": actual,
            "mean_effective_per_K": actual/span,
            "author_bound_fraction_over_quoted_span": bound,
            "author_bound_in_mm": grav*bound,
            "early_slope_if_carried_to_200_K_mm": grav*old_est,
            "early_slope_over_revised_bound": old_est/bound
        },
        "lead": {
            "nominal_pair_mass_kg": mass, "scenarios": cases,
            "conditional_max_specific_p_delta_v_J_kg":
                chem["estimated_specific_volume_change_bound_m3_per_kg"]*chem["assumed_external_pressure_Pa"],
            "revised_bound_over_unit_energy_effect_20_220": bound/fraction,
            "NIST_to_Schott_15_215": cases["Schott_1916_example"]["rest_energy_fraction_assuming_enthalpy_stored"]/h["schott_fractional_estimate"]
        },
        "prospective_geometry": {
            "radii_m_order_cal_near_far_holdout": radii,
            "common_offset_m_at_near": displacement,
            "fitted_mass_ratio_if_offset_zero": observed,
            "hot_cold_ratios_mass_only": [observed]*3,
            "hot_cold_ratios_offset_only": translation,
            "absolute_two_model_gap_at_heldout_radius": abs(translation[2]-observed),
            "weights_on_z_near_far": [w,1-w],
            "error_inferred_intercept_per_max_error_in_z": gain,
            "max_error_per_z_for_disjoint_eta_zero_one_boxes":
                (1 - 1/(1+fraction).sqrt())/(2*gain),
            "alternative_A_with_common_length_scale": rescale**2
        }
    }


def compact(value):
    if isinstance(value, D):
        return float(format(value, ".13g"))
    if isinstance(value, dict):
        return {k: compact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"),
                        parse_float=D, parse_int=D)
    output = json.dumps(compact(run(inputs)), indent=2, ensure_ascii=False) + "\n"
    target = HERE/"results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != output:
            raise SystemExit("1996 results mismatch")
    else:
        target.write_text(output, encoding="utf-8")
    print("1996", hashlib.sha256(output.encode()).hexdigest()[:12])
