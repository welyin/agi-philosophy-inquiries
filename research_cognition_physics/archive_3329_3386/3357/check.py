"""Recompute the JILA clock/force comparison and the single-band recoil matrix."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def bloch(depth, q, cutoff):
    modes = np.arange(-cutoff, cutoff + 1)
    diagonal = (q[:, None] + 2 * modes) ** 2 - depth / 2
    off = np.diag(np.full(2 * cutoff, -depth / 4), 1)
    matrices = np.broadcast_to(off + off.T, (len(q), len(modes), len(modes))).copy()
    matrices[:, np.arange(len(modes)), np.arange(len(modes))] = diagonal
    energies, states = np.linalg.eigh(matrices)
    # The lowest eigenvector can be chosen real positive everywhere.
    first = states[:, :, 0] * np.sign(states[:, cutoff, 0])[:, None]
    return energies, first


def spectroscopy(depth, recoil_Hz, split_Hz, momentum_ratio, points=256, cutoff=8):
    q = -1 + 2 * np.arange(points) / points
    energy, initial = bloch(depth, q, cutoff)
    folds = np.floor((q + momentum_ratio + 1) / 2).astype(int)
    shifted_q = q + momentum_ratio - 2 * folds
    _, final = bloch(depth, shifted_q, cutoff)
    overlap = np.zeros(points)
    for fold in np.unique(folds):
        rows = folds == fold
        columns = np.arange(2 * cutoff + 1)
        valid = columns[(columns + fold >= 0) & (columns + fold <= 2 * cutoff)]
        overlap[rows] = (initial[rows][:, valid] * final[rows][:, valid + fold]).sum(axis=1)

    harmonics = np.arange(1, 31)
    cosines = np.cos(np.pi * q[:, None] * harmonics)
    coefficients = np.mean(energy[:, 0, None] * cosines, axis=0)
    weights = 2 * recoil_Hz * coefficients / (split_Hz * harmonics)

    def stark_phase(momentum):
        return np.sin(np.pi * momentum[:, None] * harmonics) @ weights

    recoil_matrix = overlap * np.exp(1j * (stark_phase(q) - stark_phase(shifted_q)))
    # exp(i*pi*l*q') differs from exp(i*pi*l*q) by a constant at each l.
    amplitudes = abs(np.fft.ifft(recoil_matrix))
    intra = np.mean(overlap ** 2)
    assert abs(np.dot(amplitudes, amplitudes) - intra) < 2e-12
    normalized = {str(order): amplitudes[order] / amplitudes[0] for order in range(-5, 6)}
    hf = 0.5 + 0.5 * np.mean((initial[:, :-1] * initial[:, 1:]).sum(axis=1))
    return {
        "nearest_neighbor_hopping_Hz": -coefficients[0] * recoil_Hz,
        "minimum_interband_gap_in_ladder_units": min(energy[:, 1] - energy[:, 0]) * recoil_Hz / split_Hz,
        "mean_cos_squared": hf,
        "clock_recoil_probability_retained_in_lowest_band": intra,
        "absolute_Rabi_amplitude_divided_by_carrier": normalized,
    }


def calculate(inputs):
    si = inputs["SI"]
    clock, ramsey, ladder = [inputs[k] for k in ("Bothwell_2022", "Aeppli_2022", "Aeppli_2024")]
    h, c = si["h_J_s"], si["c_m_s"]
    mass = si["atomic_mass_constant_kg"] * si["Sr87_mass_u"]
    nu, nu_lattice = si["clock_carrier_Hz"], si["nominal_lattice_magic_Hz"]
    split = ladder["neighbor_splitting_Hz"]
    d = c / (2 * nu_lattice)
    recoil = h / (8 * mass * d ** 2)
    g_survey = clock["survey_g_m_s2_rounded_four_digits"]
    g_ws = h * split / (mass * d)
    s_ws = -g_ws / c ** 2 * 1e17
    s_clock = clock["published_downward_slope_per_mm_in_1e_minus20"]
    uncertainty = clock["published_standard_uncertainty"]
    t = ladder["Rabi_pulse_s"]
    depths = sorted(ramsey["text_comparison_depths_Er"] + ramsey["other_spectroscopy_depths_Er"])
    bands = {}
    for depth in depths:
        row = spectroscopy(depth, recoil, split, nu / nu_lattice)
        refined = spectroscopy(depth, recoil, split, nu / nu_lattice, points=512, cutoff=10)
        for order in range(-5, 6):
            a = row["absolute_Rabi_amplitude_divided_by_carrier"][str(order)]
            b = refined["absolute_Rabi_amplitude_divided_by_carrier"][str(order)]
            assert abs(a - b) < 2e-10
        bands[str(depth)] = row
    common_force_bound = h * recoil * clock["trap_depth_gradient_Er_per_mm_magnitude"] * 1000
    band_factor = bands[str(clock["clock_depth_Er"])]["mean_cos_squared"]
    delta_site = nu * g_ws * d / c ** 2
    return {
        "mass_kg": mass, "nominal_spacing_m": d, "recoil_Hz": recoil,
        "clock_probe_phase_per_site_rad": math.pi * nu / nu_lattice,
        "g_inferred_from_ladder_with_nominal_spacing_m_s2": g_ws,
        "splitting_from_rounded_survey_Hz": mass * g_survey * d / h,
        "survey_printing_half_unit_in_splitting_Hz": mass * 0.0005 * d / h,
        "downward_predicted_redshift_per_mm_in_1e_minus20": s_ws,
        "clock_to_ladder_gradient_ratio": s_clock / s_ws,
        "clock_to_ladder_ratio_one_clock_standard_uncertainty": uncertainty / abs(s_ws),
        "difference_in_reported_clock_standard_uncertainties": (s_clock - s_ws) / uncertainty,
        "clock_mass_fraction_hnu_over_Mc2": h * nu / (mass * c ** 2),
        "metric_clock_step_nHz": delta_site * 1e9,
        "metric_clock_gradient_microHz_per_mm": -s_ws * 1e-20 * nu * 1e6,
        "differential_potential_gradient_N_for_metric_signal": h * nu * g_ws / c ** 2,
        "common_potential_gradient_N_for_ladder": h * split / d,
        "common_optical_force_bound_12Er_N": common_force_bound,
        "common_optical_acceleration_bound_12Er_m_s2": common_force_bound / mass,
        "common_optical_ladder_magnitude_12Er_Hz_model": common_force_bound * band_factor * d / h,
        "pure_measured_differential_lattice_shift_fraction_of_metric": abs(
            clock["differential_lattice_shift_per_mm_in_1e_minus21"] * 0.1 / s_ws),
        "ladder_cycles_in_2024_Rabi_time": split * t,
        "ladder_cycles_uncertainty_from_frequency": ladder["neighbor_splitting_std_Hz"] * t,
        "ladder_cycles_allowance_from_timing": split * ladder["timing_allowance_s"],
        "light_flight_time_over_mm_s": 0.001 / c,
        "ideal_metric_phase_rad_over_1mm_in_offsite_coherence_time":
            2 * math.pi * abs(s_ws) * 1e-20 * nu * ramsey["offsite_Ramsey_decay_s"],
        "band_model_by_depth_Er": bands,
    }


def close(current, expected):
    if isinstance(current, dict):
        return current.keys() == expected.keys() and all(close(v, expected[k]) for k, v in current.items())
    return math.isclose(current, expected, rel_tol=2e-9, abs_tol=1e-21)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    path = HERE / "results.json"
    if args.check:
        assert close(result, json.loads(path.read_text(encoding="utf-8"))), "results differ"
        print("3357 clock gradient, force ladder, recoil matrix and convergence OK")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
