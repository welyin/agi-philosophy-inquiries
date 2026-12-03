"""Predict a finite electrical pulse and a terminal number read from bright-ion residues."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


def close(x, y, atol=1e-12):
    np.testing.assert_allclose(x, y, rtol=2e-11, atol=atol)


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [clean(item) for item in value]
    return float(f"{value:.11g}")


def box_evolution(omega, direction, step_intervals):
    # Normal coordinates have unit mass. Advance their exact forced Newton equations.
    position = np.zeros(len(omega))
    momentum = np.zeros(len(omega))
    for duration, field in step_intervals:
        cs, sn = np.cos(omega*duration), np.sin(omega*duration)
        acceleration = direction*field
        position, momentum = (cs*position + sn*momentum/omega + (1-cs)*acceleration/omega**2,
                              -omega*sn*position + cs*momentum + sn*acceleration/omega)
    return (momentum**2 + (omega*position)**2)/2


def compute():
    cfg = read("inputs.json")
    history = read(cfg["previous_ion_calibration"])
    units = read(cfg["si_units"])["units"]
    charge, planck = float(units["elementary_charge_C"]), float(units["h_J_s"])
    u = float(units["u_c2_eV"][0])*charge/float(units["c_m_s"])**2
    masses = u*np.array(cfg["nominal_u"])
    freq = np.array(history["Ca40_Ca40H_stray_trap_measured_mhz"])*1e6
    omega = 2*np.pi*freq
    l, h = omega**2
    z0 = l+(h-l)*cfg["design_antiresonance_fraction_of_squared_frequency_interval"]
    coupling = math.sqrt((z0-l)*(h-z0))
    if cfg["negative_offdiagonal_stiffness"]:
        coupling = -coupling
    eigenvalues, axes = np.linalg.eigh([[l+h-z0, coupling], [coupling, z0]])
    close(eigenvalues/omega**2, 1)
    # Each column is the participation of the two actual positions in one mode.
    participation = axes / np.sqrt(masses[:, None])
    local = participation[0]
    common = np.sum(participation, axis=0)
    A = local**2
    B = local*common
    coefficients = {"uniform": B**2/A, "compensated": (B-2*A)**2/A}
    close(coefficients["uniform"], common**2)
    close(coefficients["compensated"], (common-2*local)**2)
    close(masses[0]*sum(A), 1)
    close(masses[0]*sum(B), 1)

    width = cfg["rect_width_us"]*1e-6
    spacing = cfg["side_center_offset_us"]*1e-6
    cs, sinc = np.cos(omega*spacing), np.sinc(freq*width)
    side = (sinc[1]-sinc[0])/(2*(sinc[0]*cs[0]-sinc[1]*cs[1]))
    phi = width*sinc*(1+2*side*cs)
    close(phi/phi[0], 1.)
    amplitude = cfg["pulse_voltage_field_V_m"]*charge
    impulse = amplitude*phi
    periods = [(width, side*amplitude), (spacing-width, 0.), (width, amplitude),
               (spacing-width, 0.), (width, side*amplitude)]
    thermal = np.array(cfg["thermal_mean_occupations"])
    rows = {}
    for label, signs in [("uniform", [1, 1]), ("compensated", [-1, 1])]:
        predicted = impulse**2*coefficients[label]/2
        mechanical = box_evolution(omega, np.array(signs)@participation, periods)
        close(predicted/mechanical, 1.)
        n = predicted/(planck*freq)
        p0 = math.exp(-sum(n))
        # Independent Poisson sum with the true mode energies (ground start).
        work = prob = 0.
        for i in range(23):
            for j in range(23):
                weight = p0*n[0]**i/math.factorial(i)*n[1]**j/math.factorial(j)
                prob += weight
                work += weight*planck*(freq[0]*i + freq[1]*j)
        close(prob, 1.)
        close(work/predicted.sum(), 1.)
        rows[label] = {"weights_times_bright_mass":masses[0]*coefficients[label],
                       "average_deposited_energy_J":predicted.sum(), "mean_number_added":n,
                       "ground_input_two_mode_vacuum_probability":p0,
                       "thermal_input_final_vacuum_probability":
                           np.prod(np.exp(-n/(1+thermal))/(1+thermal))}
    same_work = impulse[0]**2*sum(1/masses)/2
    for row in rows.values():
        close(row["average_deposited_energy_J"]/same_work, 1.)
    # Add the same unresolved relative coordinate of two constituents, only
    # change its internal spring. All bright-end calibration residues agree.
    hidden_work = impulse[0]**2/(2*masses[1])
    hidden = []
    for pole in range(2):
        extra = hidden_work/(planck*freq[pole])
        hidden.append({"frequency_Hz":freq[pole],"total_all_mode_work_J":same_work+hidden_work,
                       "all_mode_vacuum_after_uniform":rows["uniform"]["ground_input_two_mode_vacuum_probability"]*np.exp(-extra)})
    # Strict sensitivity of the pulse shape to a real frequency offset in either line.
    max_deviation = max(history["Ca40_Ca40H_printed_uncertainty_mhz"])*1e6
    flat_error = 2*np.pi*(width**2/4+2*abs(side)*spacing*width)*max_deviation/abs(phi[0])
    read_gap = rows["compensated"]["ground_input_two_mode_vacuum_probability"]-rows["uniform"]["ground_input_two_mode_vacuum_probability"]
    return clean({"approx_design_frequencies_Hz":freq,"design_z0_frequency_Hz":np.sqrt(z0)/(2*np.pi),
        "calibration_residues_A_and_B_times_bright_mass":[masses[0]*A,masses[0]*B],
        "rectangular_side_amplitude":side,"effective_time_s":phi[0],
        "programs":rows, "half_separation_vacuum_probability":read_gap/2,
        "relative_amplitude_error_if_printed_frequency_widths_are_hard":flat_error,
        "two_program_energy_difference_over_nominal_bound":4*flat_error,
        "same_charge_composite_competitors":hidden})


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    result=compute()
    encoded=json.dumps(result,indent=2,sort_keys=True)+"\n"
    if args.check:
        if result != read("results.json"):
            raise SystemExit("stored results differ")
    else:
        (HERE/"results.json").write_text(encoded,encoding="utf8")
    print("2204 mechanical residues and true finite-pulse occupations PASS",
          hashlib.sha256(encoded.encode()).hexdigest()[:12])
