"""Compare frozen atom-recoil inferences to independent clock templates."""
import argparse
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).parent


def calculate(inputs):
    cs, ucs = map(Decimal, inputs["cs_inverse"])
    rb, urb = map(Decimal, inputs["rb_inverse"])
    prior = HERE.parents[1] / "archive_1046_1062/1059/public_inputs.json"
    frozen = json.loads(prior.read_text(encoding="utf-8"))["alpha_inverse"]
    assert [cs, rb] == [Decimal(frozen[tag]["value"]) for tag in ("Cs2018", "Rb2020")]
    assert [ucs, urb] == [Decimal(frozen[tag]["u"]) for tag in ("Cs2018", "Rb2020")]
    z = inputs["marginal_widths"]
    central = float((rb/cs).ln())
    lower = float(((rb-z*urb)/(cs+z*ucs)).ln())
    upper = float(((rb+z*urb)/(cs-z*ucs)).ln())
    assert 0 < lower < central < upper
    cs_dates = [date.fromisoformat(value) for value in inputs["cs_date_box"]]
    rb_dates = [date.fromisoformat(value) for value in inputs["rb_project_box"]]
    span = max(abs((left-right).days) for left in cs_dates for right in rb_dates)/365.25
    years = inputs["years_envelope"]
    assert span < years
    delta_potential = inputs["topocentric_potential_range_envelope_c2"]
    responses = {"concurrent": 1, "frozen_tables_ideal_Cs_reference":
                 (2+inputs["cs_hyperfine_relative_rydberg_alpha_sensitivity"])/2}
    def clock_test(block):
        s, ds = block["drift_per_year"]
        k, dk = block["potential_coupling"]
        slow = abs(s) + z * ds
        gravity = abs(k) + z * dk
        std_bound = max(abs(s)/ds, abs(k)/dk) + z
        protocols = {}
        for label, response in responses.items():
            joint_numerator = response * std_bound * (ds * years + dk * delta_potential)
            protocols[label] = {
                "response": response,
                "max_abs_pure_linear_recoil_log_difference": response * slow * years,
                "max_abs_pure_solar_recoil_log_difference": response * gravity * delta_potential,
                "pure_linear_min_years_to_lower_recoil": lower / (response * slow),
                "pure_solar_min_abs_coefficient_for_lower_recoil": lower / (response * delta_potential),
                "if_joint_GLS_design_is_known_joint_bound_times_1_minus_abs_rho": joint_numerator,
                "abs_rho_necessary_for_mixed_alias_to_reach_lower_recoil": 1-joint_numerator/lower}
        return {"max_individual_abs_drift": slow, "max_individual_abs_solar_coefficient": gravity,
                "protocols": protocols}
    def dictionary(alpha, atomic_mass, electron_mass, ref, laser):
        # All frequencies use a common auxiliary representation with h=c=1.
        ryd = alpha**2 * electron_mass/2
        recoil = laser**2/(2*atomic_mass)
        return ryd/ref, atomic_mass/electron_mass, 2*(recoil/ref)/(laser/ref)**2
    initial = dictionary(.0073, 48, 1, 3, 11)
    shifted = dictionary(.0073*1.002, 48, 1, 3, 11*1.6)
    live = (2*shifted[0]*shifted[1]*shifted[2])**.5
    frozen_tables = (2*initial[0]*initial[1]*shifted[2])**.5
    assert abs(live/.0073-1.002) < 1e-13 and abs(frozen_tables/.0073-1) < 1e-13
    hfs_mass_fraction = {atom:freq/(inputs["rest_Hz_per_u"]*inputs["nominal_mass_u"][atom])
                         for atom, freq in inputs["hyperfine_Hz"].items()}
    old = json.loads((HERE.parent / "3253/inputs.json").read_text(encoding="utf-8"))
    alpha_data = inputs["yb_extension_2023"]
    assert equal_units(old["ptb"]["alpha_drift_1e_minus18_per_year"], alpha_data["drift_per_year"], 1e-18)
    assert old["ptb"]["alpha_solar_coefficient"] == alpha_data["potential_coupling"]
    anchor = inputs["Cs_anchor_E3"]
    assert old["ptb"]["E3_Cs_drift"] == anchor["ratio_slope_in_1e_minus18_per_year"]
    assert old["ptb"]["E3_Cs_cosine"] == anchor["ratio_annual_cosine_in_1e_minus18"]
    assert old["electronic_K"]["Yb_E3"] == anchor["relative_rydberg_K"]
    def maxabs(pair):
        return abs(pair[0]) + z * pair[1]
    abs_K = abs(2 + anchor["relative_rydberg_K"])
    drift_per_y = .5 * (abs_K * maxabs(alpha_data["drift_per_year"]) +
                        1e-18 * maxabs(anchor["ratio_slope_in_1e_minus18_per_year"]))
    solar_coeff = .5 * (abs_K * maxabs(alpha_data["potential_coupling"]) +
                        1e-18 * maxabs(anchor["ratio_annual_cosine_in_1e_minus18"])
                        / inputs["earth_sun_annual_amplitude_c2"])
    return {"round":3255, "recoil_log_alpha_Cs_minus_Rb":central,
            "marginal_box_positive_gap": [lower,upper],
            "max_epoch_separation_from_documented_outer_dates_year":span,
            "benchmark_epoch_separation_year":years,
            "comparison_2021_overlapping_data":clock_test(inputs["yb_frozen_2021"]),
            "frozen_3253_extension_2023":clock_test(inputs["yb_extension_2023"]),
            "frozen_tables_Cs_reference_absorbed_by_measured_E3_over_Cs": {
                "linear_top_per_year": drift_per_y, "linear_max_over_window": drift_per_y*years,
                "solar_abs_coefficient_top": solar_coeff, "solar_max_over_window": solar_coeff*delta_potential,
                "years_required_to_lower_recoil_if_linear":lower/drift_per_y},
            "necessary_recoil_product_bias_log_abs_at_fixed_tables":2*central,
            "single_hyperfine_interval_fraction_of_atomic_rest_energy":hfs_mass_fraction,
            "toy_dictionary_ratios_for_true_0p2_percent_alpha_increase":{
                "all_measurements_local":live/.0073,"imported_tables_and_fixed_mass_clock":frozen_tables/.0073},
            "ISS_relative_recoil_frequency_width":
                inputs["iss_measured_recoil_kHz_and_width"][1]/inputs["iss_measured_recoil_kHz_and_width"][0]}


def equal_units(unit_values, values, scale):
    return all(abs(a * scale - b) <= abs(b)*1e-12 for a, b in zip(unit_values, values, strict=True))


def clean(value):
    if isinstance(value, dict):
        return {key:clean(item) for key,item in value.items()}
    if isinstance(value,list):
        return [clean(item) for item in value]
    return float(f"{value:.12g}") if isinstance(value,float) else value


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=clean(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    dest=HERE/"results.json"
    if args.check:
        assert json.loads(dest.read_text(encoding="utf-8"))==result
        print("3255 verified")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
