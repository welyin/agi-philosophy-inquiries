"""Two independent cold-atom ports. Run with --write to register, --check to compare."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


def walk(interaction, tilt):
    """Two bosons, open bipartite chain, localized double occupancy."""
    sites = tuple(range(-5, 6))
    pairs = list(itertools.combinations_with_replacement(sites, 2))
    lookup = {pair: number for number, pair in enumerate(pairs)}
    h = np.zeros((len(pairs), len(pairs)))
    for col, pair in enumerate(pairs):
        u, v = pair
        h[col, col] = interaction * (u == v) - tilt * (u + v)
        for source in set(pair):
            for target in (source - 1, source + 1):
                if target in sites:
                    moved = list(pair)
                    moved.remove(source)
                    moved.append(target)
                    row = lookup[tuple(sorted(moved))]
                    h[row, col] = -math.sqrt(pair.count(source) * (1 + pair.count(target)))
    eig, basis = np.linalg.eigh(h)
    # Several snapshots test the probability of every site pair.
    times = (0.4, 1.3, 2.8, 4.7)
    initial = lookup[(0, 0)]
    probabilities = np.abs(basis @ (np.exp(-1j * eig[:, None] * times)
                                     * basis[initial, :, None])) ** 2
    mirror = [lookup[(-y, -x)] for x, y in pairs]
    centre = np.array([0.5 * (x + y) for x, y in pairs])
    return probabilities, probabilities[mirror], centre @ probabilities


def walking_symmetry():
    positive, _, _ = walk(3.5, 0.0)
    negative, _, _ = walk(-3.5, 0.0)
    flat_error = np.max(abs(positive - negative))
    right, _, drift = walk(2.4, 0.5)
    left, reflected, back = walk(-2.4, 0.5)
    assert max(flat_error, np.max(abs(right - reflected)), np.max(abs(drift + back))) < 2e-12
    return {"flat_density_symmetry": True, "reflected_tilt_density_symmetry": True,
            "tilt_density_difference_without_reflection": float(np.max(abs(right - left))),
            "repulsive_drift_last_in_sites": float(drift[-1])}


def band_energy(j, u, k):
    return math.copysign(math.hypot(u, 4 * j * math.cos(k / 2)), u)


def quarter_shift(j, u, force):
    return (band_energy(j, u, math.pi / 2) - band_energy(j, u, 0)) / (2 * force)


def edge_ratio(j, u, k, offset):
    e = band_energy(j, u, k)
    g = 4 * j * math.cos(k / 2) * math.cos(offset)
    return ((e + g) / (e - g)) ** 2


def driven_pair(j, u, force, sites, steps):
    """Full relative-motion dynamics, including the scattering continuum on a ring."""
    cos_q = np.cos(2 * math.pi * np.arange(sites) / sites)
    adjacency = np.roll(np.eye(sites), 1, axis=0) + np.roll(np.eye(sites), -1, axis=0)

    def eigenstate(k):
        h = -2 * j * math.cos(k / 2) * adjacency
        h[0, 0] += u
        eig, basis = np.linalg.eigh(h)
        index = -1 if u > 0 else 0
        return eig[index], basis[:, index]

    e0, state = eigenstate(0)
    state = state.astype(complex)
    duration = 1 / (8 * force)
    dt = duration / steps
    kick = np.exp(-1j * math.pi * u * dt)
    for step in range(steps):
        midpoint = (step + 0.5) * (math.pi / 2) / steps
        state[0] *= kick
        kinetic = -4 * j * math.cos(midpoint / 2) * cos_q
        state = np.fft.ifft(np.exp(-2j * math.pi * dt * kinetic) * np.fft.fft(state))
        state[0] *= kick
    _, target = eigenstate(math.pi / 2)
    end_kinetic = -4 * j * math.cos(math.pi / 4) * cos_q
    ef = sum(end_kinetic * abs(np.fft.fft(state)) ** 2) / sites + u * abs(state[0]) ** 2
    assert abs(np.linalg.norm(state) - 1) < 2e-10
    return float((ef - e0) / (2 * force)), float(abs(target @ state) ** 2)


def compute():
    j, u, force = 80.0, 279.0, 5.0
    coarse = driven_pair(j, u, force, 64, 1024)
    fine = driven_pair(j, u, force, 128, 4096)
    attractive = driven_pair(j, -u, force, 128, 4096)
    assert abs(coarse[0] - fine[0]) < 2e-5 and abs(coarse[1] - fine[1]) < 2e-5
    assert abs(fine[0] + attractive[0]) < 2e-9 and abs(fine[1] - attractive[1]) < 2e-9
    corners = list(itertools.product((74, 86), (u * 0.97, u * 1.03)))
    shifts = [quarter_shift(jj, uu, force) for jj, uu in corners]
    ratios = [edge_ratio(jj, uu, 0.2 * math.pi, 0.1 * math.pi) for jj, uu in corners]
    curvature = -4 * j ** 2 / band_energy(j, u, 0)
    return {
        "bias_and_data": {
            "Winkler_at_10Er_J_over_h_approx_Hz": 63, "Winkler_pair_decay_fit_ms": 700,
            "decay_over_calculated_single_atom_time": 0.700 * 4 * 63,
            "Preiss_table_S1_fig4III_J_over_h_Hz": [80, 6],
            "U_over_h_Hz": 279, "typical_U_fractional_calibration": 0.03,
            "E_over_h_Hz_fit_of_density": 34, "pair_period_from_same_fit_ms": 1000 / 68,
            "single_period_from_same_fit_ms": 1000 / 34,
            "Preiss_reported_frequency_observation": "frequency doubled",
        },
        "Fock_localized_sign_test": walking_symmetry(),
        "band_prediction_same_magnitude_U_and_different_signed_U": {
            "K_zero_signed_curvature_h_Hz_per_dimensionless_K_squared": [curvature, -curvature],
            "K_zero_relative_momentum_edge_to_centre": [edge_ratio(j, u, 0, 0), edge_ratio(j, -u, 0, 0)],
            "finite_K_and_equal_relative_bin_ratio_lower_repulsive": min(ratios),
            "finite_K_and_equal_relative_bin_ratio_upper_attractive": 1 / min(ratios),
            "weak_gradient_benchmark_energy_per_site_over_h_Hz": force,
            "quarter_pair_period_ms": 1000 / (8 * force),
            "repulsive_adiabatic_shift_sites": quarter_shift(j, u, force),
            "repulsive_adiabatic_shift_calibration_corners": [min(shifts), max(shifts)],
            "finite_gradient_repulsive_shift_sites_and_bound_survival": list(fine),
            "finite_gradient_attractive_shift_sites_and_bound_survival": list(attractive),
            "step_and_size_change_below_2e-5": True,
        },
    }


def comparable(data):
    if isinstance(data, dict):
        return {k: comparable(v) for k, v in data.items()}
    if isinstance(data, list):
        return [comparable(x) for x in data]
    return round(data, 8) if isinstance(data, float) else data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    result = comparable(compute())
    if args.write:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != result:
        raise SystemExit("independent results mismatch")
    print("3216 independent calculation verified")

