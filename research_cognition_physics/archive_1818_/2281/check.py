"""Cross-check the two calibrations and the proposed finite-distance source test."""
import argparse
import hashlib
import json
from math import isclose, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def torque_kernel(radius, length):
    """Near minus far transverse force at the two ends of the same beam."""
    return 1 / radius**2 - radius / (radius**2 + length**2)**1.5


def coefficients(first, second, target):
    """Weights on the first and second rows giving the target row."""
    determinant = first[0] * second[1] - first[1] * second[0]
    return [(target[0] * second[1] - target[1] * second[0]) / determinant,
            (first[0] * target[1] - first[1] * target[0]) / determinant]


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    data, fit, model = cfg["kreuzer"], cfg["morrison_hill"], cfg["model"]
    r, d = fit["r_cm"], fit["d_cm"]
    base = torque_kernel(r, d)
    torque = model["G_cgs_for_recalculation"] * fit["end_mass_g"] * fit["cylinder_mass_g"] * d * base / 2
    design = fit["servo_torque_dyne_cm_per_record_unit"] / torque
    thermal = fit["reported_linear_fraction_per_record_unit"]
    slope = fit["thermal_fraction_slope_magnitude_per_ohm"]
    def conversion(gain):
        return {"fraction_per_signal": gain, "signal_per_thermistor_ohm": slope/gain,
                "raw_intercept_and_width": [gain * a for a in data["uncorrected_signal_at_buoyancy_zero"]]}

    calibrated = {"geometry_torque_dyne_cm": torque, "recomputed_design": conversion(design),
                  "reported_design": conversion(fit["reported_design_fraction_per_record_unit"]),
                  "reported_thermal": conversion(thermal), "design_over_thermal": design / thermal,
                  "equivalent_moved_g_per_ohm": fit["cylinder_mass_g"] * slope,
                  "corrected_intercept_and_width_g": [fit["cylinder_mass_g"]*x
                       for x in data["string_corrected_fractional_density_difference"]]}
    assert abs(torque / fit["reported_geometry_torque_dyne_cm"] - 1) < .01
    assert float(format(design, ".2g")) == fit["reported_design_fraction_per_record_unit"]
    s = model["added_port_offset_cm"]
    assert s < data["cylinder_length_and_diameter_inch"] * 2.54 / 2
    rows = []
    for multiple in model["distance_multiples"]:
        center = multiple * r
        near = torque_kernel(center-s, d) / base
        far = torque_kernel(center+s, d) / base
        rows.append({"radius_cm": center, "near": near, "far": far,
                     "sum": near+far, "difference": near-far,
                     "centered": torque_kernel(center, d)/base})
    a, b, c = rows
    odd_ratio = b["difference"] / a["difference"]
    central_ratio = b["centered"] / a["centered"]
    relative_threshold = (sqrt(central_ratio / odd_ratio)-1) / (sqrt(central_ratio / odd_ratio)+1)
    templates = [[row["centered"], row["difference"]] for row in rows]
    weights = coefficients(*templates)
    assert all(isclose(weights[0]*templates[0][i] + weights[1]*templates[1][i],
                       templates[2][i], abs_tol=1e-13) for i in (0, 1))
    # Verify identifying the two source weights with actual exchange of roles.
    for row in rows:
        heat, work = 7, 4
        forward = heat*row["near"] - work*row["far"]
        reverse = heat*row["far"] - work*row["near"]
        assert isclose((forward+reverse)/row["sum"], heat-work)
        assert isclose((forward-reverse)/row["difference"], heat+work)

    old = cfg["previous"]
    probs = json.loads((HERE / old["results"]).read_text(encoding="utf-8"))
    for key in old["path"]:
        probs = probs[key]
    assert isclose(sum(probs), 1, abs_tol=2e-10)
    mean = probs[2] - probs[0]
    energy = model["example_transfer_joule"]
    mass_g = 1000 * energy / model["speed_of_light_m_s"]**2
    width = calibrated["corrected_intercept_and_width_g"][1]
    return {"round": cfg["round"], "same_tank_calibration": calibrated,
            "point_geometry_conditional": {"rows": rows, "difference_ratio_2_to_1": odd_ratio,
                "sum_ratio_2_to_1": b["sum"]/a["sum"], "center_ratio_2_to_1": central_ratio,
                "max_individual_relative_error_separating_ratios": relative_threshold,
                "third_distance_weights_on_first_two_for_bulk_plus_transfer": weights},
            "old_material_all_ready": {"prob_down_zero_up": probs, "mean_signed_quanta": mean,
                 "nonzero_fraction": probs[0]+probs[2]},
            "scale_only": {"one_joule_equivalent_g": mass_g,
                  "near_distance_transfer_equivalent_g": a["difference"]*mass_g,
                  "mean_multiple_of_old_width_for_unit_joule": mean*a["difference"]*mass_g/width,
                  "signed_net_joules_for_old_width": energy*width/(a["difference"]*mass_g)},
            "status": "one original gravitational run, independent design model, three-distance slot test unmeasured"}


def tidy(value):
    if isinstance(value, dict):
        return {k: tidy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [tidy(v) for v in value]
    if isinstance(value, float):
        return float(f"{value:.12g}")
    return value


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    payload = (json.dumps(tidy(run()), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path = HERE / "results.json"
    if p.parse_args().check:
        if payload != path.read_bytes():
            raise SystemExit("2281 output mismatch")
    else:
        path.write_bytes(payload)
    print("2281", hashlib.sha256(payload).hexdigest()[:12])
