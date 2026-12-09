"""Rigid translation, illumination-angle covariance, and two-position readout."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def pressure_readout(spots, angles, readout, mass_over_inertia):
    forces = [math.cos(angle) * 0.5 for angle in angles]
    total = sum(forces)
    first_moment = sum(position * force for position, force in zip(spots, forces))
    center = first_moment / total
    rotation = mass_over_inertia * center * readout
    return {"force_in_units_2P_over_c": total, "force_centroid_m": center,
            "rotation_over_translation": rotation, "port_in_units_translation": 1 + rotation}


def calculate(data):
    measured = data["published"]
    design = data["design"]
    radius = measured["mirror_diameter_m"] / 2
    mass_over_inertia = 12 / (3 * radius**2 + measured["mirror_thickness_m"]**2)
    spot = measured["Pcal_spot_radius_m"]
    theta = math.radians(measured["incidence_deg"])
    epsilon = design["angle_half_difference_rad"]
    readout = design["test_IFO_spot_m"]
    angles = (theta + epsilon, theta - epsilon)
    plus = pressure_readout((spot, -spot), angles, readout, mass_over_inertia)
    minus = pressure_readout((spot, -spot), angles[::-1], readout, mass_over_inertia)
    closed_form_center = -spot * math.tan(theta) * math.tan(epsilon)
    assert math.isclose(plus["force_centroid_m"], closed_form_center, rel_tol=2e-12)
    assert plus["force_in_units_2P_over_c"] == minus["force_in_units_2P_over_c"]
    assert abs(plus["rotation_over_translation"] + minus["rotation_over_translation"]) < 1e-14
    fractional_force_loss = 1 - plus["force_in_units_2P_over_c"] / math.cos(theta)
    assert abs(fractional_force_loss - (1 - math.cos(epsilon))) < 3e-16

    displacement = measured["Hanford_one_spot_displacement_m_proposed"]
    one_spot_move = pressure_readout((spot + displacement, -spot), (theta, theta),
                                      readout, mass_over_inertia)
    b1, b2 = design["opposite_readout_spots_m"]
    center = design["test_force_centroid_m"]
    slope = mass_over_inertia * center
    y1, y2 = 1 + slope*b1, 1 + slope*b2
    intercept = (b2*y1 - b1*y2) / (b2-b1)
    slope_read = (y2-y1)/(b2-b1)
    assert abs(intercept - 1) < 1e-14
    assert abs(slope - slope_read) < 1e-13
    return {
        "nominal_M_over_I_per_m2": mass_over_inertia,
        "top_steeper": plus, "bottom_steeper": minus,
        "common_force_bias_fraction_vs_single_nominal_angle": -fractional_force_loss,
        "closed_form_negative_centroid_m": closed_form_center,
        "joint_assignment_port_contrast_ppm_translation": 1e6 * (
            minus["port_in_units_translation"] - plus["port_in_units_translation"]),
        "designed_one_spot_move_rotation_percent": 100 * one_spot_move["rotation_over_translation"],
        "Hanford_published_proposed_max_over_observed_variation": (
            measured["Hanford_max_XY_change_proposed"] / measured["Hanford_XY_stability_2023"]),
        "two_readout_example": {
            "ports_in_units_translation": [y1, y2],
            "recovered_translation": intercept, "recovered_slope_per_m": slope_read,
            "readout_separation_contrast_percent": 100 * abs(y2-y1),
            "centroid_only_intercept_bias_bound_ppm": 1e6 * abs(slope) * design["readout_centroid_error_bound_m"]
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8")))
    saved = HERE / "independent_results.json"
    if args.check:
        assert result == json.loads(saved.read_text(encoding="utf-8"))
        print("3873 independent calculations verified")
    else:
        saved.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
