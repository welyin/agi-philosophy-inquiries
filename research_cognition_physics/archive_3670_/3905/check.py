"""Bound and test deterministic passive transfer to a thermal mechanical endpoint."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def fmt(value):
    return float(f"{value:.9g}")


def evolve_segment(generator, diffusion, duration):
    modes, vectors = np.linalg.eig(generator)
    inverse = np.linalg.inv(vectors)
    evolution = (vectors * np.exp(modes * duration)) @ inverse
    pair_rates = modes[:, None] + modes.conj()[None, :]
    integral = np.expm1(pair_rates * duration) / pair_rates
    noise_modes = inverse @ diffusion @ inverse.conj().T
    covariance = vectors @ (integral * noise_modes) @ vectors.conj().T
    return evolution, covariance


def solve(cfg):
    carried = json.loads((HERE / cfg["bell_calibration"]).read_text(encoding="utf-8"))
    h = carried["planck_Js"]
    k = carried["kB_J_K"]
    tau = 2 * math.pi
    gamma = tau * cfg["magnon_linewidth_over_2pi_Hz"]
    kappa = tau * cfg["cavity_linewidth_over_2pi_Hz"]
    loss = min(gamma, kappa)
    ports = tau * sum(cfg["input_ports_linewidths_over_2pi_Hz"])
    damping = tau * cfg["mechanical_linewidth_over_2pi_Hz"]
    g0 = tau * cfg["g0_favorable_over_2pi_Hz"]
    n_bath = 1 / math.expm1(h * cfg["mechanical_freq_Hz"] / (k * cfg["room_bath_K"]))
    photon_joule = h * cfg["frequency_input_lower_bound_Hz"]
    p_cap = cfg["admitted_total_on_chip_peak_W"]
    # Empty passive carrier bank, both inputs, arbitrary phases and detunings.
    pump_bound = 4 * ports * (p_cap / photon_joule) / loss**2
    threshold = loss * damping * n_bath / g0**2
    ratio = pump_bound / threshold
    assert ratio < 1
    g_limit = g0 * math.sqrt(pump_bound)

    # A nonconstant pulse is held out from the analytic bound. Include a
    # coherently coupled cavity, independent cold auxiliary channels, and only
    # the mechanical hot bath. Times and matrices are in units of 1/loss.
    total_transfer = np.eye(3, dtype=complex)
    thermal = np.zeros((3,3), dtype=complex)
    diffusion = np.diag([0, 0, (damping/loss)*n_bath])
    g_am = tau * cfg["cavity_magnon_coupling_over_2pi_Hz"]
    time = 0.0
    budget = 0.0
    for duration, amplitude, phase in zip(cfg["synthetic_gate_gamma_units"],
                                         cfg["synthetic_relative_magnon_pump_amplitudes"],
                                         cfg["synthetic_pump_phase_rad"], strict=True):
        coupling = amplitude * g_limit * np.exp(1j * phase)
        coherent = np.array([[0, g_am, 0], [g_am, 0, coupling.conjugate()],
                             [0, coupling, 0]], dtype=complex)
        gen = (-1j * coherent - np.diag([kappa,gamma,damping])/2)/loss
        step, added = evolve_segment(gen, diffusion, duration)
        total_transfer = step @ total_transfer
        thermal = step @ thermal @ step.conj().T + added
        budget += (abs(coupling)**2 / (damping*n_bath*loss)
                   * math.exp(-time) * -math.expm1(-duration))
        time += duration
    eta = abs(total_transfer[2,1])**2
    noise = thermal[2,2].real
    assert 0 < eta/noise <= budget < ratio and noise > eta
    alpha = cfg["program_check_input_coherent_amplitude"]
    # Normal-ordered vacuum background does not enter the mean-signal gain.
    coherent_shift = abs(total_transfer[2,1] * alpha)
    assert math.isclose(coherent_shift**2 / alpha**2, eta, rel_tol=1e-12)
    return {
        "thermal_bath_occupation":fmt(n_bath),
        "optimistic_minimum_mode_linewidth_rad_s":fmt(loss),
        "minimum_carrier_quanta_for_bound_to_allow_non_EB":fmt(threshold),
        "pump_quanta_cap_from_registered_ports":fmt(pump_bound),
        "maximum_G_over_2pi_Hz":fmt(g_limit/tau),
        "all_pulses_eta_over_added_noise_upper_bound":fmt(ratio),
        "minimum_added_noise_over_eta_for_nonzero_transfer":fmt(1/ratio),
        "input_power_W_at_which_sufficient_exclusion_bound_expires":fmt(p_cap/ratio),
        "trial_duration_microseconds":fmt(1e6*time/loss),
        "trial_bath_noise_on_vacuum_input_quanta":fmt(noise),
        "trial_signal_transfer_probability":fmt(eta),
        "trial_eta_over_added_noise":fmt(eta/noise),
        "trial_integrated_bound":fmt(budget),
        "trial_output_coherent_displacement_magnitude":fmt(coherent_shift),
        "same_gain_cold_bath_qubit_pair_negativity":fmt(eta/2),
        "same_gain_hot_bath_qubit_pair_negativity":0,
        "status":"conditional_passive_Gaussian_model_exclusion_not_channel_tomography",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = solve(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    if args.check:
        assert json.loads((HERE/"results.json").read_text(encoding="utf-8")) == result
        print("3905: arbitrary-pulse bound and finite thermal exchange checked")
    else:
        print(json.dumps(result, indent=2))
