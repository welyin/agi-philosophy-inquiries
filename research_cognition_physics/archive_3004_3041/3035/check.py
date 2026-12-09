"""Infer the finite cell, then test the open marked composite in two independent bases."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def matrices(lengths, cfg, seam=0.0):
    n = len(lengths) + 1
    mass = np.zeros((n, n))
    stiffness = np.zeros((n, n))
    rho = cfg["density"]
    for i, length in enumerate(lengths):
        loc = np.s_[i:i + 2, i:i + 2]
        mass[loc] += rho * length * np.eye(2) / 2
        stiffness[loc] += rho * cfg["speed"]**2 / length * np.array([[1, -1], [-1, 1]])
    stiffness += cfg["m"]**2 * mass
    if seam:
        stiffness[1, 1] += seam * (lengths[0] - lengths[1])**2
    return mass, stiffness


def transfer(length, omega, cfg):
    compliance = length / (cfg["density"] * cfg["speed"]**2)
    h = cfg["density"] * (omega**2 - cfg["m"]**2) * length / 2
    kick = np.array([[1., 0.], [-h, 1.]])
    drift = np.array([[1., compliance], [0., 1.]])
    return kick @ drift @ kick


def stationary(lengths, omega, cfg, seam=0.0):
    mass, stiffness = matrices(lengths, cfg, seam)
    dyn = stiffness - omega**2 * mass
    free = dyn[1:, 1:]
    ratio = np.linalg.solve(free, -dyn[1:, 0])
    cell1, cell2 = [transfer(length, omega, cfg) for length in lengths]
    contact = np.array([[1., 0.], [seam * (lengths[0] - lengths[1])**2, 1.]])
    composite = cell2 @ contact @ cell1
    assert np.isclose(1 / composite[1, 1], ratio[-1])
    assert np.isclose(np.linalg.det(composite), 1)
    epsilon = cfg["dynamic_stiffness_entry_error_per_cell"]
    amp = np.linalg.norm(np.linalg.inv(free), np.inf)
    assert 3 * epsilon * amp < 1
    bound = amp * epsilon * (1 + 3 * np.linalg.norm(ratio, np.inf)) / (1 - 3 * amp * epsilon)
    return {"frequency": omega, "interface": ratio[0], "free_end": ratio[1],
            "half_trace": np.trace(composite) / 2, "load_correction_bound": bound,
            "total_ratio_bound": bound + cfg["readout_ratio_error"]}


def pulse(lengths, cfg):
    mass, stiff = matrices(lengths, cfg)
    free_mass = mass.diagonal()[1:]
    invsqrt = 1 / np.sqrt(free_mass)
    vals, basis = np.linalg.eigh(invsqrt[:, None] * stiff[1:, 1:] * invsqrt[None, :])
    freq = np.sqrt(vals)
    drive = basis.T @ (-invsqrt * stiff[1:, 0])
    amp, om = cfg["pulse"]["amplitude"], cfg["pulse"]["omega"]
    stop = 2 * np.pi / om
    coeff = amp * drive

    def modal(t):
        u = (1 - np.cos(freq * t)) / vals - (np.cos(om*t) - np.cos(freq*t)) / (vals - om**2)
        v = np.sin(freq*t) / freq - (freq*np.sin(freq*t) - om*np.sin(om*t)) / (vals - om**2)
        return coeff * u, coeff * v

    last, speed = modal(stop)
    energy = (speed @ speed + (vals * last) @ last) / 2
    xi, weights = np.polynomial.legendre.leggauss(40)
    work = 0.0
    for t, weight in zip(stop * (1 + xi) / 2, weights):
        x = amp * (1 - np.cos(om*t))
        velocity = amp * om * np.sin(om*t)
        acceleration = amp * om**2 * np.cos(om*t)
        q = invsqrt * (basis @ modal(t)[0])
        source_force = mass[0, 0] * acceleration + stiff[0, 0] * x + stiff[0, 1:] @ q
        work += weight * source_force * velocity * stop / 2
    assert np.isclose(work, energy, rtol=2e-12, atol=1e-16)
    windows = []
    width = cfg["pulse"]["read_width"]
    for t in cfg["pulse"]["coast_read_centres"]:
        coasting = last * np.cos(freq*t) + speed / freq * np.sin(freq*t)
        mean = invsqrt * (basis @ (coasting * np.sinc(freq * width / (2 * np.pi))))
        gain = (stop + t + width/2) / (np.min(free_mass) * np.min(freq))
        bound = (gain * cfg["pulse"]["residual_force_l2"]
                 + cfg["pulse"]["initial_position_contribution"] + cfg["pulse"]["position_reader"])
        assert bound < cfg["pulse"]["per_window_position_budget"]
        windows.append({"time_after_source_off": t, "interface": mean[0], "free_end": mean[1],
                        "conditional_position_error_bound": bound})
    return {"natural_frequencies": freq.tolist(), "source_duration": stop,
            "source_work": work, "stored_energy": energy, "coast_window_means": windows}


def evaluate(cfg):
    a, c, m = cfg["a"], cfg["speed"], cfg["m"]
    lens = cfg["cells"]
    row = cfg["absolute_calibration"]
    density = 2 * row["one_end_force_per_common_displacement"] / (
        row["length"] * (m**2 - row["frequency"]**2))
    assert np.isclose(density, cfg["density"])
    fits = []
    for length in [a] + lens:
        x = np.array(cfg["bloch_cosines"])
        y = m**2 + 2*c**2*(1 - x)/length**2
        mu = (2*y[1] - y[2] - y[0]) / (y[2] - y[0])
        eps = cfg["squared_frequency_error"]
        fits.append({"length": length, "omega_squared": y.tolist(), "cross_mass_ratio": mu,
                     "cross_mass_ratio_error_bound": 4*eps / (abs(y[2] - y[0]) - 2*eps)})
    alternatives = []
    for lengths in [lens, list(reversed(lens))]:
        alternatives.append({"lengths": lengths, "stationary": [
            stationary(lengths, omega, cfg) for omega in cfg["spectral_read_frequencies"]],
            "with_contact_end_ratio_at_first_frequency": stationary(
                lengths, cfg["spectral_read_frequencies"][0], cfg,
                cfg["contact_spring_example"])["free_end"], "pulse": pulse(lengths, cfg)})
    pos, neg = [a0["stationary"][0] for a0 in alternatives]
    assert pos["free_end"] > pos["total_ratio_bound"] and neg["free_end"] < -neg["total_ratio_bound"]
    assert np.isclose(pos["half_trace"], neg["half_trace"])
    gamma = 4.0
    omega = np.sqrt(m**2 + c**2 * gamma)
    single, half = transfer(a, omega, cfg), transfer(a / 2, omega, cfg)
    defect = np.trace(half @ half - single) / 2
    assert np.isclose(defect, gamma**2 * a**4 / 32)
    return {"density_from_common_endpoint": density, "bloch_fits": fits, "arrangements": alternatives,
            "finite_cell_subdivision": {"frequency": omega, "whole_halftrace": np.trace(single)/2,
            "two_pieces_halftrace": np.trace(half @ half)/2, "defect": defect}}


def same(actual, saved):
    if isinstance(actual, dict):
        return actual.keys() == saved.keys() and all(same(v, saved[k]) for k, v in actual.items())
    if isinstance(actual, list):
        return len(actual) == len(saved) and all(same(x, y) for x, y in zip(actual, saved))
    return np.isclose(actual, saved, rtol=2e-10, atol=2e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = evaluate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    file = HERE / "results.json"
    if args.write:
        file.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif not same(result, json.loads(file.read_text(encoding="utf-8"))):
        raise AssertionError("3035 results differ from saved output")
    print("3035 OK")
