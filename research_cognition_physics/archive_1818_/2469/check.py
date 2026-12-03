"""Mechanical work and one-cycle recovery from the same split seed and force."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
SEED_DIR = HERE.parents[2] / "猜想/知行闭环的分化与物质生成猜想/闭环分化验证"
sys.path.insert(0, str(SEED_DIR))
import quantum_recursive_ports as original

HBAR = 6.62607015e-34 / (2 * np.pi)
KB = 1.380649e-23
MICRO_EV = 1.602176634e-25


def split_seed():
    actual, clock = original.tick(original.seed(0, 0), 0, 7)
    state = actual[1, 0, 0, :2, :2, 0, 0, 0].reshape(4)
    np.testing.assert_allclose(state, np.array([1, 0, 0, 1]) / np.sqrt(2), atol=1e-14)
    return clock, float(2 * abs(state[0] * state[3].conjugate()))


def oscillator_check(config, omega, mass, force, separation, readout):
    """Propagate joint coherences and both populations in a truncated Fock basis."""
    size = config["fock_states"]
    zero_point = np.sqrt(HBAR / (2 * mass * omega))
    lowering = np.diag(np.sqrt(np.arange(1, size)), 1)
    position = (lowering + lowering.T) * zero_point
    energy0 = np.arange(size) + 0.5
    ham1 = np.diag(energy0) + force * position / (HBAR * omega)
    energy1, eigen1 = np.linalg.eigh(ham1)
    positions, basis = np.linalg.eigh(position)
    mask = np.exp(-((positions[:, None] - positions[None, :]) / readout) ** 2 / 8)
    temp = config["hot_K"]
    weights = np.exp(-(energy0 - energy0[0]) * HBAR * omega / (KB * temp))
    weights /= sum(weights)
    rho = np.diag(weights)
    half0 = np.diag(np.exp(-1j * np.pi * energy0))
    half1 = (eigen1 * np.exp(-1j * np.pi * energy1)) @ eigen1.T
    cross = half0 @ rho @ half1.conj().T
    branch1 = half1 @ rho @ half1.conj().T
    turn_separation = np.trace(position @ (branch1 - rho)).real
    np.testing.assert_allclose(turn_separation / separation, -2, atol=3e-8)

    def meter(matrix):
        return basis @ ((basis.T @ matrix @ basis) * mask) @ basis.T

    echo = abs(np.trace(half0 @ meter(cross) @ half1.conj().T))
    closed_echo = abs(np.trace(half0 @ cross @ half1.conj().T))
    energy_gain = (np.trace(np.diag(energy0) @ (meter(rho) - rho))
                   + np.trace(ham1 @ (meter(branch1) - branch1))).real * HBAR * omega / 2
    expected_echo = np.exp(-separation ** 2 / (2 * readout ** 2))
    expected_gain = HBAR ** 2 / (8 * mass * readout ** 2)
    free_visibility = np.exp(-(force * separation) / (HBAR * omega)
                             / np.tanh(HBAR * omega / (2 * KB * temp)))
    np.testing.assert_allclose([echo, closed_echo, abs(np.trace(cross))],
                               [expected_echo, 1, free_visibility], atol=1e-7)
    np.testing.assert_allclose(energy_gain / expected_gain, 1, atol=1e-7)
    # Repeat independently by summing the two spectra at the dressed crossing.
    shift = force * separation / (2 * HBAR * omega)
    occ = np.exp(-(energy1 + shift - energy0[0]) * HBAR * omega / (KB * temp))
    frac = sum(occ) / (sum(occ) + sum(np.exp(-(energy0 - energy0[0]) * HBAR * omega / (KB * temp))))
    np.testing.assert_allclose(frac, 0.5, atol=1e-10)
    return {"dressed_crossing_fraction": round(frac, 9),
            "turn_mean_separation_pm": round(turn_separation * 1e12, 6),
            "analytic_unread_turn_visibility": float(format(free_visibility, ".8g")),
            "direct_unread_turn_visibility_rounded_9dp": round(float(abs(np.trace(cross))), 9),
            "full_period_unread_visibility": round(float(closed_echo), 7),
            "full_period_meter_visibility": round(float(echo), 7),
            "mean_mechanical_meter_input_microeV": round(energy_gain / MICRO_EV, 7)}


def compute():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    spring = cfg["spring_N_per_m"]
    gap = cfg["sector_separation_nm"] * 1e-9
    width = cfg["readout_rms_nm"] * 1e-9
    omega = 2 * np.pi * cfg["frequency_Hz"]
    mass, force = spring / omega ** 2, spring * gap
    cold, hot = cfg["cold_K"], cfg["hot_K"]
    end = cfg["positive_endpoint_in_hot_thermal_units"] * KB * hot
    window = np.linspace(0, end / force, 20001)
    loads = {t: -force / (1 + np.exp(force * window / (KB * t))) for t in (cold, hot)}
    integrand = loads[cold] - loads[hot]
    mechanical_work = float(np.sum((integrand[:-1] + integrand[1:]) * np.diff(window) / 2))
    tail = KB * (hot * np.log1p(np.exp(-end / (KB * hot)))
                 - cold * np.log1p(np.exp(-end / (KB * cold))))
    one_side = KB * (hot - cold) * np.log(2)
    np.testing.assert_allclose(mechanical_work / (one_side - tail), 1, atol=5e-8)
    clock, coherence = split_seed()
    dynamic = oscillator_check(cfg, omega, mass, force, gap, width)
    # Two physical momentum densities with the same mean and variance.
    # Integrate their characteristic functions in units of the doublet offset.
    delta = 2 * gap
    impulse = np.pi * HBAR / (2 * delta)
    u = np.linspace(-10, 10, 16001)
    std = 0.25
    def density(center, sigma):
        return np.exp(-((u - center) / sigma) ** 2 / 2) / (np.sqrt(2 * np.pi) * sigma)
    pair = (density(-1, std) + density(1, std)) / 2
    single = density(0, np.sqrt(1 + std ** 2))
    summaries = []
    for distribution in (pair, single):
        mass_weights = distribution / sum(distribution)
        variance = float(mass_weights @ (u ** 2))
        visibility = abs(mass_weights @ np.exp(1j * np.pi * u / 2))
        pulse_energy = impulse ** 2 * variance / (2 * mass)
        minimum = HBAR ** 2 * np.arccos(visibility) ** 2 / (2 * mass * delta ** 2)
        assert pulse_energy >= minimum - 1e-14 * MICRO_EV
        summaries.append({"visible": round(float(visibility), 8),
                          "kick_energy_microeV": round(pulse_energy / MICRO_EV, 8)})
    np.testing.assert_allclose([row["visible"] for row in summaries],
                               [0, np.exp(-17 * np.pi ** 2 / 128)], atol=1e-8)
    assert summaries[0]["kick_energy_microeV"] == summaries[1]["kick_energy_microeV"]
    return {"round": 2469, "seed_clock": clock, "initial_two_child_visibility": round(coherence, 12),
            "oscillator_mass_kg": float(f"{mass:.10g}"),
            "conditional_force_pN": round(force * 1e12, 7),
            "crossing_shift_microeV": round(force * gap / (2 * MICRO_EV), 7),
            "half_window_pm": round(end / force * 1e12, 7),
            "half_work_infinite_microeV": round(one_side / MICRO_EV, 7),
            "finite_window_tail_microeV": round(tail / MICRO_EV, 7),
            "positive_half_work_hot_minus_cold_on_system_microeV": round(mechanical_work / MICRO_EV, 7),
            "symmetric_full_window_hot_minus_cold_work": 0, **dynamic,
            "minimum_mechanical_energy_for_orthogonal_pointer_microeV":
                round(np.pi ** 2 * HBAR ** 2 / (8 * mass * delta ** 2 * MICRO_EV), 8),
            "same_energy_pointer_doublet_and_gaussian": summaries,
            "phase_corrected_pair_fidelity_with_meter": round((1 + dynamic["full_period_meter_visibility"]) / 2, 7)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = compute()
    dest = HERE / "results.json"
    if check:
        if json.loads(dest.read_bytes()) != result:
            raise SystemExit("Mechanical predictions differ from the saved values")
    else:
        dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
