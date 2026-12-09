"""Cross-check two state-specific cyclotron ratios and two distinct photon tags."""

import argparse
import json
from math import hypot, isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def compute(data):
    mass_unit = data["uc2_keV"]
    ref_energy = (data["mass_85Rb_u"] - data["charge_reference_85Rb"] * data["electron_mass_u"]) * mass_unit
    ref_energy += data["reference_ionization_energy_approx_keV"]
    scale = ref_energy * data["charge_ion"] / data["charge_reference_85Rb"]
    ground_ratio = data["reference_over_ground"]
    isomer_ratio = data["reference_over_isomer"]
    spec = data["spectroscopic_gap_keV"]
    spec_error = data["spectroscopic_gap_uncertainty_keV"]
    trap = data["isomer_doublet_keV"]
    trap_error = data["isomer_doublet_total_uncertainty_keV"]
    ground_energy = scale * ground_ratio
    ratio_prediction = ground_ratio + spec / scale
    # The figure reports this scale (not an independently fitted absolute frequency).
    nu_nominal = data["nominal_cyclotron_axis_Hz"]
    branches = []
    for pair in data["branches"]:
        upper = pair["upper_transition_keV"]
        photon = pair["lower_photon_keV"]
        predicted_lower_gap = trap - upper
        photon_prediction = predicted_lower_gap * (1 - predicted_lower_gap / (2 * (ground_energy + predicted_lower_gap)))
        branches.append({
            "upper_step_keV": upper, "lower_photon_measured_keV": photon,
            "predicted_lower_gap_keV": predicted_lower_gap,
            "predicted_free_rest_photon_keV": photon_prediction,
            "observed_minus_predicted_photon_keV": photon - photon_prediction,
            "spectroscopic_path_sum_keV_rounded_inputs": upper + photon
        })
    spec_ratio = trap / spec
    ratio_error = hypot(trap_error / spec, trap * spec_error / spec**2)
    scale_residual = (trap - spec) / hypot(trap_error, spec_error)
    assert isclose(scale * (isomer_ratio - ground_ratio), data["joint_fit_keV"], abs_tol=0.1)
    assert abs(scale_residual) < 1 and ratio_prediction > ground_ratio
    assert abs(branches[0]["observed_minus_predicted_photon_keV"]) < trap_error
    assert abs(branches[1]["observed_minus_predicted_photon_keV"]) < trap_error
    ground_sigma = data["reference_over_ground_sigma"]
    isomer_sigma = data["reference_over_isomer_sigma"]
    lower_difference = branches[1]["lower_photon_measured_keV"] - branches[0]["lower_photon_measured_keV"]
    upper_difference = branches[0]["upper_step_keV"] - branches[1]["upper_step_keV"]
    assert lower_difference * upper_difference > 0
    return {
        "round": data["round"], "scale_keV_per_external_frequency_ratio": scale,
        "ground_ion_rest_energy_keV": ground_energy,
        "held_out_reference_over_isomer_predicted": ratio_prediction,
        "held_out_reference_over_isomer_measured": isomer_ratio,
        "isomer_ratio_measured_minus_predicted_ppb_absolute": (isomer_ratio - ratio_prediction) * 1e9,
        "difference_of_published_ratios_as_energy_keV": scale * (isomer_ratio - ground_ratio),
        "difference_sigma_range_over_arbitrary_correlation_keV_using_total_marginals": [
            scale * abs(ground_sigma - isomer_sigma), scale * (ground_sigma + isomer_sigma)
        ],
        "predicted_ground_over_isomer_minus_one_ppm": spec / ground_energy * 1e6,
        "predicted_doublet_spacing_Hz_at_nominal_fig6_scale": nu_nominal * spec / (ground_energy + spec),
        "tableI_doublet_spacing_Hz_at_nominal_fig6_scale": nu_nominal * (isomer_ratio - ground_ratio) / isomer_ratio,
        "tableIII_primary": {"trap_minus_spectroscopy_keV": trap - spec,
                             "combined_sigma_keV": hypot(trap_error, spec_error),
                             "residual_over_combined_sigma": scale_residual,
                             "inertial_to_spectroscopic_ratio": spec_ratio, "ratio_sigma_first_order": ratio_error},
        "lower_line_holdouts": branches,
        "line_separation_measured_keV": lower_difference,
        "line_separation_predicted_from_upper_steps_keV": upper_difference,
        "as_assigned_closure_keV": lower_difference - upper_difference,
        "swapped_assignment_closure_keV": lower_difference + upper_difference,
        "swapped_rejection_equal_absolute_error_per_line_threshold_keV": abs(lower_difference + upper_difference) / 4,
        "max_free_photon_recoil_at_full_gap_eV": spec**2 / (2 * ground_energy) * 1000,
        "mass_excess_using_spectroscopy_excluded_from_validation_keV": data["ground_mass_excess_using_spectroscopy_excluded_keV"]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    result = compute(data)
    saved = json.loads(json.dumps(result), parse_float=lambda number: float(format(float(number), ".12g")))
    path = ROOT / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != saved:
            raise SystemExit("3892 results differ")
        print("3892 verified")
    else:
        path.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
        print("3892 results saved")


if __name__ == "__main__":
    main()
