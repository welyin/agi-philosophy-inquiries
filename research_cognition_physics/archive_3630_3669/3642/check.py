"""Sr2RuO4: propagate published stress slopes to two held-out lengths."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def calculate(data):
    heat = data["calorimetry"]
    volume = heat["molar_volume_cm3"] * 1e-6
    jump = heat["jump_C_over_T_mJ_mol_K2_approx"]
    axes = ("a", "c")
    stress = data["stress_sources"]
    lengths = data["dilatometry_holdout"]
    # slope is in mK/GPa, jump in mJ/(mol K^2), alpha in 10^-8/K
    alpha_unit = 1e-3 * 1e-12 * 1e8 / volume
    rows = {}
    for axis in axes:
        slope = stress[axis]["slope_mK_GPa"]
        width = stress[axis]["width_mK_GPa"]
        obs = lengths[axis]["jump_1e8_per_K"]
        obs_width = lengths[axis]["width_1e8_per_K"]
        length_factor = lengths[axis]["length_mm_approx"] * 10
        predicted = -alpha_unit * jump * slope
        rows[axis] = {
            "predicted_jump_1e8_per_K": predicted,
            "stress_only_width_1e8_per_K": alpha_unit * jump * width,
            "measured_minus_predicted_1e8_per_K": obs - predicted,
            "predicted_length_slope_jump_pm_per_K": predicted * length_factor,
            "measured_length_slope_jump_pm_per_K": obs * length_factor,
            "effective_heat_jump_mJ_mol_K2": -obs / (alpha_unit * slope),
            "effective_heat_jump_quoted_box": [
                (-obs - obs_width) / (alpha_unit * (slope + width)),
                (-obs + obs_width) / (alpha_unit * (slope - width)),
            ],
        }

    common = [
        max(row["effective_heat_jump_quoted_box"][0] for row in rows.values()),
        min(row["effective_heat_jump_quoted_box"][1] for row in rows.values()),
    ]
    assert common[0] <= common[1]
    sa, sc = (stress[i]["slope_mK_GPa"] for i in axes)
    wa, wc = (stress[i]["width_mK_GPa"] for i in axes)
    aa, ac = (lengths[i]["jump_1e8_per_K"] for i in axes)
    ea, ec = (lengths[i]["width_1e8_per_K"] for i in axes)
    ratio = sc / sa
    ratio_box = [(sc - wc) / (sa + wa), (sc + wc) / (sa - wa)]
    fraction = heat["inclusion_mass_mg_assumed"] / heat["sample_mass_mg"]
    required_fractions = [1 - jump * (1 - fraction) / g for g in common]
    gamma = heat["normal_gamma_mJ_mol_K2_approx"]

    def apparent_normal(f):
        return (1 - f) * gamma["214"] + f * heat["molar_mass_ratio_214_to_327_approx"] * gamma["327"]

    compliance = [[jump * 1e-3 / volume * (x * 1e-12) * (y * 1e-12)
                   for y in (sa, sc)] for x in (sa, sc)]
    assert math.isclose(compliance[0][1], compliance[1][0], rel_tol=1e-14)
    assert math.isclose(compliance[1][1], ratio ** 2 * compliance[0][0], rel_tol=1e-14)
    high = data["finite_load_holdout_c"]
    delta_T = sc * 1e-3 * high["stress_GPa"]
    return {
        "lengths": rows,
        "common_heat_jump_quoted_box_mJ_mol_K2": common,
        "direction": {
            "stress_ratio_c_to_a": ratio,
            "stress_ratio_box": ratio_box,
            "observed_length_ratio_c_to_a": ac / aa,
            "observed_ratio_box": [(abs(ac) - ec) / (abs(aa) + ea),
                                   (abs(ac) + ec) / (abs(aa) - ea)],
            "c_from_measured_a_1e8_per_K": ratio * aa,
            "c_from_measured_a_box_1e8_per_K": [ratio_box[1] * (aa - ea), ratio_box[0] * (aa + ea)],
            "nominal_null_observed_jump_1e8_per_K": ac - ratio * aa,
            "null_load_linear_Tc_shift_max_mK_within_box":
                data["proposed_compensating_c_stress_MPa"] * 1e-3 * (wc + ratio * wa),
        },
        "impurity_only_counterfactual": {
            "published_fraction_assumed": fraction,
            "required_fraction_box": required_fractions,
            "required_mass_box_mg": [f * heat["sample_mass_mg"] for f in required_fractions],
            "published_calibration_implied_normal_gamma_mJ_mol_K2": apparent_normal(fraction),
            "required_apparent_normal_gamma_box_mJ_mol_K2": [apparent_normal(f) for f in required_fractions],
        },
        "single_smooth_transition_quasistatic_compliance_jump_Pa_inv_in_110_c_order": compliance,
        "strong_c_load": {"linear_prediction_K": delta_T,
                          "reported_minus_linear_K": high["delta_Tc_K_approx"] - delta_T},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    path = HERE / "results.json"
    if args.check:
        if result != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3642: archived results differ")
        print("3642: OK")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
