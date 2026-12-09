"""Independent finite-packet and two-way optical transduction audit (round 3848)."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
INPUT = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))


def packet_force(k_times_a, x_site, rms_sites, phase):
    return math.cos(k_times_a * x_site + phase) * math.exp(
        -0.5 * (k_times_a * rms_sites) ** 2
    )


def checked_contrast(k_times_a, edge_rms, core_rms, phase):
    """101 minus 020; dimensionless relative to probe energy times wave number."""
    sites = (-1, 0, 1)
    widths = (edge_rms, core_rms, edge_rms)
    occupations = (1, -2, 1)
    analytic = sum(n * packet_force(k_times_a, x, s, phase)
                   for n, x, s in zip(occupations, sites, widths))
    nodes, weights = np.polynomial.hermite.hermgauss(40)
    numeric = 0.0
    for n, x, s in zip(occupations, sites, widths):
        positions = x + math.sqrt(2.0) * s * nodes
        numeric += n * float(weights @ np.cos(k_times_a * positions + phase))
    assert abs(analytic - numeric / math.sqrt(math.pi)) < 1e-13
    return analytic


def calculate():
    design = INPUT["two_mode_probe_design_only"]
    a = INPUT["source_pair_lattice_spacing_m"]
    rms = design["gaussian_rms_in_lattice_spacings"]
    low, high = design["width_box_in_lattice_spacings"]
    phase_max = math.radians(design["phase_bound_degrees"])
    h = design["planck_J_s_exact"]
    c = design["light_speed_m_s_exact"]
    k = math.pi / a
    energy = h * design["potential_amplitude_over_h_Hz"]
    alternating = checked_contrast(math.pi, rms, rms, 0)
    common = checked_contrast(2 * math.pi, rms, rms, 0)
    common_mismatch = abs(checked_contrast(2 * math.pi, low, high, 0))
    alt_min = abs(checked_contrast(math.pi, high, high, phase_max))
    assert math.isclose(alt_min, 4 * packet_force(math.pi, 0, high, phase_max))
    assert abs(common) < 1e-14
    delta_force = energy * k * alternating
    delta_power = c * abs(delta_force) / 2
    wavelength = 4 * a
    photon_energy = h * c / wavelength
    efficiency = design["detection_efficiency"]
    baseline = design["power_in_monitored_port_W"]
    duration = design["pin_read_s_per_preparation"]
    z = design["target_signal_to_counting_sd"]
    # Independent photon counts with bright-port powers symmetric about baseline.
    signal_counts = efficiency * delta_power * duration / photon_energy
    noise_counts = math.sqrt(2 * efficiency * baseline * duration / photon_energy)
    snr = signal_counts / noise_counts
    cells = design["simultaneous_cells_max_for_chosen_subarray"]
    time_per_preparation = z**2 * 2 * photon_energy * baseline / (efficiency * delta_power**2)
    comparison = INPUT["comparison_optomechanics"]
    trans = comparison["one_way_power_transmittance_t_squared_measured"]
    eff = comparison["mode_efficiency_eta_squared_estimate"]
    return {
        "pair_101_minus_020": {
            "alternating_dimensionless_force": alternating,
            "common_dimensionless_force_identical_widths": common,
            "alternating_debye_waller_nominal": -alternating / 4,
            "alternating_fraction_of_point_signal_lower_bound": alt_min / 4,
            "common_unequal_width_max_absolute_in_units_Ak_common": common_mismatch,
            "common_unequal_width_max_fraction_of_point_alternating_signal": common_mismatch / 2,
            "alternating_virtual_source_differential_N": delta_force,
            "assumed_lossless_collinear_atomic_power_modulation_abs_W": delta_power,
        },
        "proposed_direct_photon_counting": {
            "probe_vacuum_wavelength_m": wavelength,
            "one_cell_signal_counts_per_pair_of_exposures": signal_counts,
            "count_difference_sd": noise_counts,
            "one_cell_snr": snr,
            "cells_needed_for_target_in_one_pair_of_exposures": math.ceil(z / snr),
            "one_cell_integration_s_per_preparation_for_target": time_per_preparation,
            "chosen_subarray_integration_s_per_preparation_for_target": time_per_preparation / cells**2,
            "chosen_subarray_pairs_of_exposures_for_target": math.ceil((z / (snr * cells))**2),
        },
        "independent_Rb_membrane_experiment_cross_direction": {
            "reverse_over_forward_cross_response_coefficient": eff * trans,
            "model_return_power_fraction_at_atoms": eff * trans**2,
            "measured_return_power_fraction_at_atoms": comparison["measured_return_power_at_atoms_over_incident_power"],
        },
    }


def check_matches(actual, expected):
    if isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for key, value in actual.items():
            check_matches(value, expected[key])
    elif isinstance(actual, int):
        assert actual == expected
    else:
        assert math.isclose(actual, expected, rel_tol=2e-12, abs_tol=1e-45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    path = HERE / "independent_results.json"
    if args.check:
        check_matches(result, json.loads(path.read_text(encoding="utf-8")))
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("3848 independent finite-packet, optical-port and two-way transfer checks passed")
