"""Recompute a two-atom Floquet clock and finite-window comparisons from the source CSV."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def static_exchange(hop, interaction):
    return 8 * hop ** 2 / (interaction + math.hypot(interaction, 4 * hop))


def floquet(hop, interaction, drive_hz, strength, steps, reference, dipole=False, contact=0.0):
    phase = 2 * np.pi * (np.arange(steps) + 0.5) / steps
    tilt = drive_hz * strength * np.cos(phase)
    # The triplet is a dark state at zero. Singlet and the two doublons remain.
    coupling = -math.sqrt(2) * hop
    one = np.array([[2 * contact, coupling, coupling], [coupling, interaction, contact],
                    [coupling, contact, interaction]])
    hams = np.broadcast_to(one, (steps, 3, 3)).copy()
    hams[:, 1, 1] += tilt
    hams[:, 2, 2] -= tilt
    energies, frames = np.linalg.eigh(hams)
    phase_factors = np.exp(-2j * np.pi * energies / (drive_hz * steps))
    evolution = (frames * phase_factors[:, None, :]) @ frames.transpose(0, 2, 1)
    period = np.eye(3, dtype=complex)
    for operator in evolution:
        period = operator @ period
    assert np.linalg.norm(period @ period.conj().T - np.eye(3)) < 2e-11
    eigenvalues, modes = np.linalg.eig(period)
    if reference is None:
        reference = np.linalg.eigh(one)[1][:, 0]
    overlaps = abs(reference.conj() @ modes)
    index = int(np.argmax(overlaps))
    assert overlaps[index] > 0.84
    mode = modes[:, index]
    exchange = np.angle(eigenvalues[index]) * drive_hz / (2 * math.pi)
    mean_cos_d = None
    if dipole:
        half = (frames * np.exp(-1j * np.pi * energies / (drive_hz * steps))[:, None, :]) @ frames.transpose(0, 2, 1)
        psi = mode.copy()
        trace = []
        for mid, full in zip(half, evolution):
            center = mid @ psi
            trace.append(abs(center[1]) ** 2 - abs(center[2]) ** 2)
            psi = full @ psi
        mean_cos_d = float(np.mean(np.cos(phase) * trace))
    return float(exchange), mode, mean_cos_d


def spectrum(hop, interaction, f, k_values, steps, contact=0.0):
    mode = None
    gaps = []
    for k in k_values:
        gap, mode, _ = floquet(hop, interaction, f, k, steps, mode, contact=contact)
        gaps.append(gap)
    return gaps


def magnitude_ratio(rows, position):
    _, base, hi0, lo0 = rows[0]
    _, signed, hi, lo = rows[position]
    width = max(hi, lo) if signed < 0 else None
    low_abs, high_abs = ((abs(signed) - width, abs(signed) + width) if width else
                         (signed - lo, signed + hi))
    return [abs(signed) / base, low_abs / (base + hi0), high_abs / (base - lo0)]


def compute(cfg):
    f = cfg["drive_Hz"]
    hop = cfg["near_resonant_hopping_Hz"][0]
    strength = [r[0] for r in cfg["blue"]]
    red_base = cfg["red"][0][1]
    red_u = cfg["interaction_Hz"]["red"][0]
    trained_hop = math.sqrt(red_base * (red_u + red_base)) / 2
    result = {"hopping_inferred_only_using_static_red_Hz": trained_hop, "clock": {}}
    for color in ("red", "blue"):
        u = cfg["interaction_Hz"][color][0]
        direct = spectrum(hop, u, f, strength, 192)
        refined = spectrum(hop, u, f, strength, 768)
        assert max(abs(a-b) for a,b in zip(direct, refined)) < 0.03
        assert abs(refined[0] - static_exchange(hop, u)) < 2e-8
        zero = []
        for ka, kb, ja, jb in zip(strength, strength[1:], refined, refined[1:]):
            if ja * jb < 0:
                left, right = ka, kb
                _, ref, _ = floquet(hop, u, f, left, 192, None)
                for _ in range(26):
                    mid = (left + right) / 2
                    val, _, _ = floquet(hop, u, f, mid, 192, ref)
                    if val * ja > 0:
                        left = mid
                    else:
                        right = mid
                zero.append((left + right) / 2)
        result["clock"][color] = {"nominal_full_Hz": refined,
                                  "red_static_trained_full_Hz": spectrum(trained_hop, u, f, strength, 384),
                                  "weakening_hopping_only_Hz": [
                                      static_exchange(hop * np.mean(np.cos(k * np.sin(
                                          2 * np.pi * np.arange(256) / 256))), u) for k in strength],
                                  "nominal_zero_K": zero}
        effective_hop = hop + cfg["estimated_density_assisted_hopping_Hz"][color][0]
        contact = cfg["estimated_overlap_V_Hz"][color][0]
        result["clock"][color]["static_overlap_extension_Hz"] = spectrum(
            effective_hop, u, f, strength, 384, contact)
    measured_red = magnitude_ratio(cfg["red"], 4)
    measured_blue = magnitude_ratio(cfg["blue"], 4)
    result["measured_rescaling_ratio_center_and_one_width_box"] = {
        "red": measured_red, "blue": measured_blue,
        "red_divided_by_blue": [measured_red[0] / measured_blue[0], measured_red[1] / measured_blue[2],
                               measured_red[2] / measured_blue[1]]}

    changes = {}
    for name, (first, last) in cfg["local_time_windows"].items():
        difference = last[1] - first[1]
        allowance = first[2] + last[2]
        changes[name] = [difference, difference - allowance, difference + allowance]
    result["singlet_fraction_difference_center_and_box"] = changes

    h = 6.62607015e-34
    mass = cfg["atomic_mass_constant_kg"] * cfg["K40_mass_u"]
    distance = 0.5e-9 * cfg["lattice_laser_wavelength_nm"] * cfg["bond_in_half_wavelengths"][0]
    per_k = h / (mass * (2 * math.pi) ** 2 * f * distance)
    lo, hi = cfg["blue"][4], cfg["blue"][6]
    d_k = hi[0] - lo[0]
    difference = hi[1] - lo[1]
    width = max(hi[2:]) + max(lo[2:])
    nominal = -difference / (d_k * f)
    dk_error = sum(cfg["phase_checked_K_uncertainties"])
    interval = [(-difference - width) / (f * (d_k + dk_error)),
                (-difference + width) / (f * (d_k - dk_error))]
    k_mid = (hi[0] + lo[0]) / 2
    _, ref, _ = floquet(hop, cfg["interaction_Hz"]["blue"][0], f, lo[0], 768, None)
    gap, ref, hf = floquet(hop, cfg["interaction_Hz"]["blue"][0], f, k_mid, 768, ref, dipole=True)
    dx = 0.0001
    left = floquet(hop, cfg["interaction_Hz"]["blue"][0], f, k_mid - dx, 768, ref)[0]
    right = floquet(hop, cfg["interaction_Hz"]["blue"][0], f, k_mid + dx, 768, ref)[0]
    slope_d = -(right - left) / (2 * dx * f)
    assert abs(slope_d - hf) < 2e-6
    result["physical_source"] = {"bond_m": distance, "mirror_motion_m_per_K": per_k,
                                  "acceleration_peak_m_per_s2_at_first_point":
                                      per_k * lo[0] * (2*math.pi*f) ** 2,
                                  "per_atom_peak_inertial_force_N_at_first_point": h*f*lo[0]/distance}
    result["Floquet_reaction"] = {
        "mean_cosine_weighted_imbalance_from_data": nominal, "one_width_source_and_clock_box": interval,
        "triplet_minus_singlet_envelope_reaction_per_pair_N": h * f / per_k * nominal,
        "nominal_model_interval_mean_cosine_imbalance":
            -(result["clock"]["blue"]["nominal_full_Hz"][6]-result["clock"]["blue"]["nominal_full_Hz"][4]) / (f*d_k),
        "model_midpoint_direct_cosine_imbalance": hf, "model_midpoint_energy_slope_imbalance": slope_d}
    return result


def matches(actual, expected):
    if isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(matches(v, expected[k]) for k, v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(expected) and all(matches(a,b) for a,b in zip(actual,expected))
    return math.isclose(actual, expected, rel_tol=2e-7, abs_tol=1e-15 if abs(actual)>1e-12 else 1e-35)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    destination = HERE / "results.json"
    if args.check:
        assert matches(result, json.loads(destination.read_text(encoding="utf-8")))
        print("3363 source-data transfer, Floquet clock, phase reversal and envelope reaction OK")
    else:
        destination.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
