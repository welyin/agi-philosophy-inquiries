"""Independent finite-wavepacket phase-null test and a measured drum benchmark."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TAU = 2 * math.pi


def potts(cfg):
    """For each lobe propagate its two harmonic components, without a time grid."""
    omega = TAU * cfg["mechanical_Hz"]
    g_am = TAU * cfg["cavity_magnon_Hz"]
    g_mb = TAU * cfg["linearized_red_coupling_Hz"]
    splitting = math.sqrt(omega**2 - 4*g_am**2)
    detuning_cavity = (-omega - splitting) / 2
    detuning_magnon = (-omega + splitting) / 2
    H = np.array([[detuning_cavity, g_am, 0], [g_am, detuning_magnon, g_mb], [0, g_mb, 0]])
    A = -1j*H - np.diag(np.array(cfg["linewidths_Hz"]) * math.pi)
    poles, vec = np.linalg.eig(A)
    residues = vec[2, :] * np.linalg.inv(vec)[:, 0]
    end = cfg["window_s"]
    split = cfg["split_s"]
    durations = np.array([split, end - split])
    port = math.sqrt(TAU * cfg["drive_port_width_Hz"])
    h = []
    for width, finish in zip(durations, (split, end)):
        q = math.pi / width
        # Integral of exp(p*t)*sin(q*t) on [0,width], with q*width=pi.
        exp_width = np.exp(poles*width)
        overlap = q*(1+exp_width)/(poles**2+q**2)
        # Check using the two independent resolvent terms.
        other = ((-exp_width-1)/(poles+1j*q) - (-exp_width-1)/(poles-1j*q))/(2j)
        assert np.allclose(overlap, other, rtol=1e-9, atol=1e-17)
        h.append(port*math.sqrt(2/width)*np.dot(residues*np.exp(poles*(end-finish)), overlap))
    h = np.asarray(h)
    phase = np.angle(h[0]/h[1])
    coefficients = np.array([abs(h[1]), abs(h[0])*np.exp(1j*phase)]) / np.linalg.norm(h)
    bright = abs(h @ coefficients)**2
    dark = abs(h @ (coefficients * [1, -1]))**2
    assert dark < 1e-25 and np.isclose(np.vdot(coefficients, coefficients), 1)
    fraction = abs(coefficients)**2
    max_phase = math.radians(cfg["phase_accuracy_deg_example"])
    center = cfg["bare_cavity_Hz"] - detuning_cavity/TAU
    return {
        "normalized_lobe_response_magnitudes": abs(h).tolist(),
        "first_last_energy_fractions": fraction.tolist(),
        "relative_phase_of_last_bright_lobe_rad": phase,
        "efficiency_bright": bright,
        "efficiency_dark": 0.0,
        "dark_efficiency_max_at_phase_tolerance": bright*math.sin(max_phase/2)**2,
        "identical_rms_bandwidth_Hz": float(np.sqrt(np.sum(fraction/(2*durations)**2))),
        "signal_center_Hz": center,
        "incident_one_photon_J": cfg["h_Js"]*center,
        "steady_carrier_energy_J": end*cfg["drive_power_W"]
    }


def transition(received_n, input_n, eta, vacuum_noise):
    # Thermal attenuator = quantum-limited attenuator followed by quantum-limited amplifier.
    gain = 1 + vacuum_noise
    keep = eta / gain
    return sum(
        math.comb(input_n, j)*keep**j*(1-keep)**(input_n-j)
        * math.comb(received_n, j)*vacuum_noise**(received_n-j)/gain**(received_n+1)
        for j in range(min(received_n, input_n)+1)
    )


def reed(cfg):
    gamma = TAU * cfg["incident_power_width_Hz"]
    peak = TAU * cfg["peak_write_width_Hz_approx"]
    y = -math.expm1(-gamma*cfg["window_s"])
    r = gamma/peak
    eta = (1-cfg["effective_fractional_LC_loss_in_heuristic_model"])*cfg["capture_probability_in_heuristic_model"]
    noise = cfg["vacuum_output_mean_quanta"]
    p = np.array(cfg["calibrated_input_populations_0_1_2"])
    residual = 1-p.sum()
    nominal = np.array([[transition(k, n, eta, noise) for n in range(3)] for k in range(3)]) @ p
    assert 0 < residual < 0.003 and 0 < eta < 1
    for n in range(3):
        assert np.isclose(sum(transition(k, n, eta, noise) for k in range(35)), 1)
    return {
        "accepted_temporal_fraction_within_write_gate": y,
        "ideal_one_port_write_of_full_exponential_adiabatic": y*y/(r+y),
        "half_received_weight_time_s_ideal": -math.log1p(-y/2)/gamma,
        "S5f_heuristic_efficiency": eta,
        "S5f_heuristic_vacuum_added_noise": noise,
        "known_input_populations_contribution_to_output": nominal.tolist(),
        "remaining_population_unallocated_at_printed_central_values": residual,
        "bounds_if_all_remaining_input_unknown": np.column_stack((nominal, nominal+residual)).tolist(),
        "measured_minus_known_input_contribution": (np.array(cfg["capture_tomography_0_1_2"]) - nominal).tolist()
    }


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true")
    modes.add_argument("--write", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    data = {"potts": potts(cfg["potts"]), "reed": reed(cfg["reed"])}
    stable = json.loads(json.dumps(data), parse_float=lambda x: float(f"{float(x):.10g}"))
    out = HERE/"independent_results.json"
    if args.write:
        out.write_text(json.dumps(stable, indent=2) + "\n", encoding="utf-8")
    else:
        assert stable == json.loads(out.read_text(encoding="utf-8"))
    print("3906 equal-energy phase null, finite window and independent drum tomography checked")


if __name__ == "__main__":
    main()
