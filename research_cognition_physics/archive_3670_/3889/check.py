"""Replay the tabulated 57Fe powder holdout, directional bounds, and thermal transfer."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def compute(inputs):
    powder = dict(inputs["powder_table_1_selected_cm_inverse_and_total_Fe_weights"])
    assignment = inputs["author_assignments_cm_inverse"]
    sample = inputs["sample"]
    controls = []
    for orientation, peaks in assignment.items():
        for peak in peaks:
            if peak > inputs["isolated_control_threshold_cm_inverse"]:
                nearest = min(powder, key=lambda center: abs(center - peak))
                controls.append({
                    "orientation": orientation, "directional_center_cm_inverse": peak,
                    "powder_center_cm_inverse": nearest, "difference_cm_inverse": nearest - peak,
                    "measured_powder_weight": powder[nearest]
                })
    band = inputs["test_band_cm_inverse"]
    weight = powder[band]
    close_weight = sum(powder[freq] for freq in inputs["neighbor_band_centers_cm_inverse"])
    budget = inputs["illustrative_error_budget_not_measured"]
    lower_trace = weight - budget["powder_fit_and_state_transfer_absolute_bound"]
    lower_y = lower_trace - budget["in_plane_upper"] - budget["normal_upper"]
    lower_contrast = lower_y - budget["in_plane_upper"]
    angle = math.radians(sample["crystal_plane_to_pyrrole_plane_deg"])
    sine2 = math.sin(angle) ** 2
    # A and B each integrate to the identity; their measured x,z coincide in both windows.
    zero = np.zeros((3, 3))
    hidden = np.diag([0.0, weight, 0.0])
    eye = np.eye(3)
    spectra = [[zero, eye], [hidden, eye - hidden]]
    for spectrum in spectra:
        assert np.allclose(sum(spectrum), eye)
        assert all(min(np.linalg.eigvalsh(matrix)) >= 0 for matrix in spectrum)
    for left, right in zip(*spectra):
        assert np.array_equal(np.diag(left)[[0, 2]], np.diag(right)[[0, 2]])

    constants = inputs["constants"]
    c = constants["c_m_s"]
    energy_J = constants["h_J_s"] * c * 100 * band
    mass_kg = constants["Fe57_mass_u_rounded"] * constants["kg_per_u"]
    thermal = {}
    for temp in sorted(sample[key] for key in (
        "powder_temperature_K", "normal_temperature_K", "in_plane_temperature_K"
    )):
        kinetic = weight * energy_J / (4 * math.tanh(energy_J / (2 * constants["k_B_J_K"] * temp)))
        thermal[str(temp)] = {
            "kinetic_meV": kinetic / constants["J_per_eV"] * 1000,
            "SOD_mm_s": -kinetic / (mass_kg * c) * 1000
        }
    two_body = constants["CO_mass_u_rounded"] / (
        constants["CO_mass_u_rounded"] + constants["Fe57_mass_u_rounded"]
    )
    assert len(controls) == 4 and all(row["difference_cm_inverse"] == 0 for row in controls)
    assert 0 < lower_contrast < lower_y < weight
    assert thermal["20"]["kinetic_meV"] < thermal["123"]["kinetic_meV"] < thermal["230"]["kinetic_meV"]
    return {
        "round": inputs["round"], "controls_above_400": controls,
        "338_band": {
            "measured_total_weight": weight, "fraction_of_entire_Fe_spectrum": weight / inputs["whole_powder_area"],
            "fraction_of_three_fitted_components": weight / close_weight,
            "gap_to_x_320_per_FWHM_min_max": [(band - 320) / f for f in reversed(sample["resolution_FWHM_cm_inverse"])],
            "gap_to_z_331_per_FWHM_min_max": [(band - 331) / f for f in reversed(sample["resolution_FWHM_cm_inverse"])],
            "nominal_axial_alignment_fraction_limit": sine2,
            "nominal_axial_alignment_absolute_limit_at_observed_trace": sine2 * weight,
            "nominal_axial_alignment_absolute_limit_at_max_budget_trace": sine2 * (2 * weight - lower_trace),
            "illustrative_y_lower": lower_y, "illustrative_y_minus_x_lower": lower_contrast,
            "equal_direction_upper_limit_for_positive_contrast_at_zero_transfer_error": weight / 3
        },
        "two_bands_same_xz_different_trace_witness": [[float(np.trace(m)) for m in s] for s in spectra],
        "507_Fe_CO_rigid_pair": {
            "predicted_Fe_kinetic_weight": two_body, "measured_powder_weight": powder[507],
            "measured_minus_prediction": powder[507] - two_body,
            "residual_over_prediction": powder[507] / two_body - 1
        },
        "338_harmonic_single_band_conditional_not_measured": {
            "energy_meV": energy_J / constants["J_per_eV"] * 1000, "per_temperature_K": thermal,
            "SOD_230_minus_20_mm_s": thermal["230"]["SOD_mm_s"] - thermal["20"]["SOD_mm_s"]
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="compare with the saved replay")
    args = parser.parse_args()
    inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    output = ROOT / "results.json"
    result = compute(inputs)
    # Round only at publication to make equal numerical results portable across libm builds.
    saved = json.loads(json.dumps(result), parse_float=lambda value: float(format(float(value), ".12g")))
    if args.check:
        if json.loads(output.read_text(encoding="utf-8")) != saved:
            raise SystemExit("3889 saved results differ")
        print("3889 verified")
    else:
        output.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("3889 results saved")


if __name__ == "__main__":
    main()
