"""Audit the same-particle source switch without inventing laser axis data."""

import argparse
import json
import math
from pathlib import Path

BASE = Path(__file__).resolve().parent


def calculate(data):
    sample = data["same_70nm_particle"]
    design = data["conditional_checks"]
    const = data["constants"]
    rates = sample["sld_temperature_rate_K_s_xyz"]
    errors = sample["sld_reported_fit_errors_K_s_xyz"]
    laser, laser_err = sample["laser_common_fit_K_s_and_error"]
    gas, gas_err = sample["gas_rate_at_reference_K_s_and_error"]
    pressures = []
    for width in design["fit_box_multipliers"]:
        # Same linear gauge zero cancels. This estimates the extra *relative*
        # gauge offset needed between runs if the whole contrast were gas.
        low_sld = min(x-width*e for x,e in zip(rates,errors))
        high_laser = laser+width*laser_err
        contrast = low_sld-high_laser
        pressures.append({
            "box_multiplier": width,
            "all_SLD_axes_lower_K_s": low_sld,
            "common_laser_offset_upper_K_s": high_laser,
            "contrast_lower_K_s": contrast,
            "gain_ratio_lower_if_only_multiplicative": low_sld/high_laser,
            "hypothetical_pressure_zero_drift_min_mbar":
                max(0, contrast)*sample["gas_reference_mbar"]/(gas+width*gas_err),
        })
    kb = const["k_B_J_per_K"]
    c, h = const["c_m_per_s"], const["h_J_s"]
    particle_energy = [kb*x/2 for x in rates]
    conversion = 3*kb*laser
    laser_power = sample["laser_focal_power_W"]
    photon_energy = h*c/sample["laser_wavelength_m"]
    time_sec = laser_power*photon_energy/conversion**2
    unknown = design["hypothetical_equal_weight_laser_triples_K_s"]
    pooled_offsets = [sum(row)/len(row) for row in unknown]
    assert all(math.isclose(v,laser) for v in pooled_offsets)
    assert max(unknown[1]) > laser+laser_err
    assert sample["separate_70nm_sld_focal_power_W"] is None
    assert all(r["contrast_lower_K_s"] > 0 for r in pressures)
    return {
        "same_sphere_switch_contrast": pressures,
        "same_pooled_laser_offset_K_s": pooled_offsets,
        "SLD_position_derived_potential_power_xyz_W": particle_energy,
        "SLD_position_derived_sum_W": sum(particle_energy),
        "SLD_conditional_virial_total_CM_sum_W": 2*sum(particle_energy),
        "laser_position_derived_one_axis_common_W": kb*laser/2,
        "laser_common_model_virial_CM_trace_W": conversion,
        "laser_common_model_fraction_of_incident_power": conversion/laser_power,
        "single_independent_Poisson_flux_reference": {
            "photon_energy_J": photon_energy,
            "one_second_reference_power_sd_W": math.sqrt(photon_energy*laser_power),
            "snr_one_averaging_time_s": time_sec,
            "snr_one_averaging_time_years": time_sec/const["seconds_per_year"],
        },
    }


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k,v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(format(value,".12g")) if isinstance(value,float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inp = json.loads((BASE/"independent_inputs.json").read_text(encoding="utf-8"))
    result = rounded(calculate(inp))
    target = BASE/"independent_results.json"
    if args.check:
        if result != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("3822 independent results differ")
        print("3822 independent check passed")
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
