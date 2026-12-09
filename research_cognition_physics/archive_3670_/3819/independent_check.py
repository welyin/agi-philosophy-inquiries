"""Independent same-paddle calibration, thermal baths, and finite gravity bounds."""

import argparse
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent


def readout(source):
    gains = source["resonant_torque_per_voltage_aNm_per_mV_xyz"]
    force = source["first_z_transition_approx_aNm"]
    return {
        "same_one_aNm_uV_xyz": [1000*force/g for g in gains],
        "one_equal_uV2_Hz_to_aNm2_Hz_xyz": [(g/1000)**2 for g in gains],
        "largest_to_smallest_input_power_for_equal_voltage_PSD": (max(gains)/min(gains))**2,
    }


def thermal(source, design, kb):
    q = design["example_Q_each_axis_not_measured"]
    hot_cold = design["hidden_baths_K"]
    weights = design["bath_damping_weights"]
    reference = design["single_reference_bath_K"]
    effective = sum(w*t for w,t in zip(weights,hot_cold))
    assert sum(weights) == 1 and effective == reference
    rates = [2*math.pi*f*1e6/q for f in source["frequency_MHz_xyz"]]
    # Scale out 2*kB*Gamma/I, the shared axis-specific prefactor.
    # Noise spectral numerator is linear in each bath's damping times T.
    diffs = []
    for ratio in design["frequency_divided_by_resonance"]:
        denom = (1-ratio**2)**2 + (ratio/q)**2
        observed_reference = reference/denom
        observed_split = sum(w*t/denom for w,t in zip(weights,hot_cold))
        diffs.append(abs(observed_reference-observed_split)/observed_reference)
    into_mode = [[kb*gamma*w*(t-effective) for w,t in zip(weights,hot_cold)] for gamma in rates]
    for pair in into_mode:
        assert math.isclose(sum(pair), 0, abs_tol=1e-36)
    return {
        "nominal_mode_linewidth_Hz_xyz": [g/(2*math.pi) for g in rates],
        "same_reduced_noise_effective_K": effective,
        "largest_relative_spectral_difference": max(diffs),
        "one_bath_heat_W_xyz": [0.0]*len(rates),
        "split_bath_mean_power_W_xyz_each_cold_hot": into_mode,
        "hot_to_cold_heat_W_per_Hz_of_linewidth": kb*math.pi*(hot_cold[1]-effective),
    }


def gravity(source, design, constant):
    r = source["simulation_disk_diameter_um"]*0.5e-6
    t = [v*1e-9 for v in source["deposited_thickness_nm_CoO_NiFe"]]
    rho_coo, rho_ni, rho_fe = source["deposition_assumed_bulk_densities_kg_m3_CoO_Ni_Fe"]
    area = math.pi*r*r
    # Upper in the explicitly declared dense-film example class.
    mass = area*(t[0]*rho_coo + t[1]*max(rho_ni, rho_fe))
    a = math.hypot(r, sum(t))
    external = design["newton_point_mass_kg"]
    distance = design["point_mass_to_film_com_m"]
    offset = design["hypothetical_offset_between_axes_m"]
    assert distance > a
    # Mean value bound for the gravitational acceleration, ||grad g|| <= 2GM/d^3.
    all_orders = 2*constant*external*mass*a*a/(distance-a)**3
    offset_extra = offset*constant*external*mass/(distance-a)**2
    # Maximal transverse torque in the leading gradient approximation to thin disks.
    quadrupole_bound = 1.5*constant*external*mass*r*r/(4*distance**3)
    return {
        "declared_film_mass_upper_kg": mass,
        "declared_outer_radius_about_com_upper_m": a,
        "exact_axisymmetric_tau_z_about_film_com_Nm": 0,
        "transverse_quadrupole_leading_term_upper_Nm": quadrupole_bound,
        "exact_all_axis_film_bound_about_com_Nm": all_orders,
        "additional_pivot_bound_for_declared_offset_Nm": offset_extra,
        "approx_published_z_transition_over_general_com_bound": source["first_z_transition_approx_aNm"]*1e-18/all_orders,
    }


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key,item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return float(format(value, ".12g")) if isinstance(value, float) else value


def calculate(data):
    source = data["same_sample"]
    design = data["conditional_tests"]
    result = {"same_sample_calibration": readout(source),
              "declared_thermal_realizations": thermal(source, design, data["k_B_J_K_exact"]),
              "declared_point_source_and_film": gravity(source, design, data["gravity_model_G_m3_kg_s2"])}
    assert result["declared_thermal_realizations"]["largest_relative_spectral_difference"] < 1e-14
    assert result["declared_point_source_and_film"]["approx_published_z_transition_over_general_com_bound"] > 1e12
    return rounded(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = json.loads((BASE/"independent_inputs.json").read_text(encoding="utf-8"))
    result = calculate(values)
    output = BASE/"independent_results.json"
    if args.check:
        if result != json.loads(output.read_text(encoding="utf-8")):
            raise SystemExit("3819 independent results differ")
        print("3819 independent check passed")
    else:
        output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
