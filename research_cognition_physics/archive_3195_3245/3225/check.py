"""Two fixed local force probes and a controlled finite-duration spectroscopic contrast."""
import argparse
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
BRIDGE = runpy.run_path(str(HERE / CFG["bridge"]))


def support_forces():
    material = BRIDGE["M"]
    route = material["INP"]["background_preparations"][CFG["background"]]
    seed, _ = material["prepare"](route)
    forces = []
    for config in BRIDGE["CONFIGS"]:
        bits = seed
        for choice, (left, right) in zip(config[:3], material["CTRL"]):
            if choice:
                bits ^= 1 << left
            if choice == 1:
                bits ^= 1 << right
        slot = config[3]
        site = material["RAIL"][slot] if slot < 3 else BRIDGE["CFG"]["mobile_rail_bridge_attachment"]
        full_force = material["static"](bits, site)[2]
        partner_force = material["static"](bits ^ material["MASK"], site)[2]
        np.testing.assert_array_equal(full_force, partner_force)
        forces.append(full_force[CFG["support_sites"]])
    return np.asarray(forces).T


def pulse(weights, gaps, frequency, scale):
    duration = CFG["hold_hbar_over_Jzz"]
    budget = CFG["integrated_drive_norm"]
    def average(detuning):
        argument = detuning * duration / 2
        return np.exp(1j * argument) * np.sinc(argument / math.pi)
    shape = (average(gaps - frequency) + average(gaps + frequency)) / 2
    first = budget * math.sqrt(np.dot(weights[1:], abs(shape[1:])**2)) / scale
    remainder = math.expm1(budget) - budget
    return [max(0., first - remainder)**2, min(1., first + remainder)**2]


def heat_capacity(gaps, beta):
    thermal_energies = beta * gaps
    occupation = np.exp(-thermal_energies)
    occupation /= occupation.sum()
    return occupation @ (thermal_energies - occupation @ thermal_energies)**2


def compute():
    diagonal = BRIDGE["diagonals"](CFG["background"])
    forces = support_forces()
    half_ranges = np.ptp(forces, axis=1) / 2
    lower, upper = CFG["passband_Jzz"]
    settings = []
    output = []
    for phase in CFG["phase_over_pi"]:
        h, derivative, _ = BRIDGE["path_operators"](math.pi * phase)
        h += np.diag(diagonal)
        energies, states = np.linalg.eigh(h)
        assert np.linalg.norm(h @ states - states * energies, ord="fro") < 1e-10
        gaps = energies - energies[0]
        weights = abs((forces * states[:, 0]) @ states)**2
        band = np.where((gaps > lower) & (gaps < upper))[0]
        peaks = band[np.argmax(weights[:, band], axis=1)]
        slopes = np.sum(states * (derivative @ states), axis=0)
        lines = []
        for w, peak in zip(weights, peaks):
            local_gap = np.min(abs(np.delete(gaps, peak)-gaps[peak]))
            lines.append({"index": int(peak), "gap_Jzz": gaps[peak],
                          "force_weight": w[peak], "nearest_other_ground_line_Jzz": local_gap,
                          "log_gap_derivative_per_radian": (slopes[peak]-slopes[0])/gaps[peak]})
        output.append(lines)
        settings.append((gaps, weights, states, peaks))
    gaps, weights, states, final_peaks = settings[1]
    _, _, initial_states, first_peaks = settings[0]
    overlaps = abs(initial_states[:, np.r_[0, first_peaks]].T @ states)**2
    assert np.array_equal(overlaps.argmax(axis=1), np.r_[0, final_peaks])
    assigned = overlaps.max(axis=1)
    gap_ratios = np.array([row["gap_Jzz"] for row in output[1]]) / [row["gap_Jzz"] for row in output[0]]
    forecast = output[0][1]["gap_Jzz"] * gap_ratios[0]
    direct = output[1][1]["gap_Jzz"]
    resonance = pulse(weights[1], gaps, direct, half_ranges[1])
    forecast_window = pulse(weights[1], gaps, forecast, half_ranges[1])
    assert resonance[0] > forecast_window[1]
    initial_gaps = settings[0][0]
    thermal = [{"beta_Jzz": beta, "initial_C_over_kB": heat_capacity(initial_gaps, beta),
                "common_rate_forecast_C_over_kB": heat_capacity(initial_gaps, beta*gap_ratios[0]),
                "final_C_over_kB": heat_capacity(gaps, beta)}
               for beta in CFG["inverse_thermal_energies_in_inverse_Jzz"]]
    return {"phase_settings": output, "overlap_squared_ground_and_two_lines": assigned.tolist(),
            "force_half_ranges": half_ranges.tolist(), "rate_multipliers": gap_ratios.tolist(),
            "final_to_initial_ratio_neutral_over_arrow": gap_ratios[1] / gap_ratios[0],
            "common_rate_forecast_for_site42_Jzz": forecast, "site42_model_gap_Jzz": direct,
            "site42_depletion_at_true_resonance": resonance,
            "site42_depletion_at_scalar_forecast": forecast_window, "internal_heat_capacity": thermal}


def rounded(item):
    if isinstance(item, dict):
        return {k: rounded(v) for k, v in item.items()}
    if isinstance(item, list):
        return [rounded(v) for v in item]
    return float(f"{item:.9g}") if isinstance(item, (float, np.floating)) else item


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    data = rounded(compute())
    path = HERE / "results.json"
    if args.parse_args().check:
        assert data == json.loads(path.read_text(encoding="utf8"))
    else:
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print("3225 both support spectra and finite pulse contrast verified")
