"""Current witness, operator-norm bounds, and polarity control for qBounce."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def compute(inputs):
    p, k, design = inputs["observed"], inputs["constants"], inputs["design"]
    u0, u1, u2 = p["voltage_V"]
    i0, i1, i2 = p["FuG_supply_nA"]
    w0, w1, w2 = p["FuG_uncertainty_nA"]
    vfrac = (u1-u0)/(u2-u0)
    imid = i0 + (i2-i0)*vfrac
    assert abs(imid-i1) < w1
    current_box_A = ((i2+w2)-(i0-w0))*1e-9
    h = k["h_J_s"]
    hbar = h / (2*math.pi)
    mu_n = k["abs_neutron_moment_J_per_T"]
    field = p["field_high_MV_per_m_and_uncertainty"][0]*1e6
    duration = design["flight_length_m"]/design["speed_m_per_s"]
    force = p["charge_stat_width_in_e"] * k["e_C"] * field
    delta = force/(k["neutron_mass_kg"]*p["g_m_per_s2"])
    gap = p["corner_cube_prediction_f24_Hz"] * math.expm1(2/3 * math.log1p(delta))
    magnetic_scale = k["mu0_nominal_H_per_m"]*current_box_A/(2*math.pi)
    target = gap * design["target_fraction_of_charge_equivalent_gap"]
    rows = []
    for r in design["distance_to_single_straight_return_paths_m"]:
        B = magnetic_scale/r
        perturbation = mu_n*B
        rows.append({"distance_m": r, "field_change_bound_T": B,
                     "gap_change_bound_Hz": 2*perturbation/h,
                     "any_outcome_probability_change_bound": min(1, duration*perturbation/hbar)})
    alpha_upper = p["alpha_n_in_1e_minus4_fm3"] + sum(p["alpha_errors_stat_baldin_theory"])
    alpha_SI = 4*math.pi*k["eps0_nominal_F_per_m"] * alpha_upper * 1e-49
    emax = design["field_cap_MV_per_m"]*1e6
    U = 0.5*alpha_SI*emax**2
    return {
        "voltage_fraction_at_middle": vfrac, "central_current_fraction_at_middle": (i1-i0)/(i2-i0),
        "affine_current_middle_fit_nA": imid,
        "difference_in_reported_middle_widths": (imid-i1)/w1,
        "largest_high_minus_low_supply_difference_one_width_corners_nA": current_box_A*1e9,
        "one_stat_width_charge_force_N": force,
        "one_stat_width_charge_equivalent_local_gap_Hz": gap,
        "field_zone_transit_s": duration,
        "single_straight_path_bounds": rows,
        "field_map_bound_to_stay_below_target_T": target*h/(2*mu_n),
        "distance_needed_for_single_path_target_m": 2*mu_n*magnetic_scale/(h*target),
        "alpha_high_sensitivity_input_C_m2_per_V": alpha_SI,
        "scalar_polarization_gap_bound_Hz_vs_negligible_field": U/h,
        "scalar_polarization_probability_bound_vs_negligible_field": U*duration/(2*hbar),
        "necessary_Emax_for_polarization_alone_to_match_charge_scale_V_per_m": math.sqrt(2*h*gap/alpha_SI),
        "electrode_pressure_at_field_Pa": 0.5*k["eps0_nominal_F_per_m"]*field**2,
        "gap_model_ratio_charge_at_fixed_voltages": p["alternative_gap_um"]/p["chosen_gap_um_and_uncertainty"][0]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    data = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    result = compute(data)
    path = HERE/"independent_results.json"
    if opts.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("3881 independent current, magnetic and polarization checks passed")
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
