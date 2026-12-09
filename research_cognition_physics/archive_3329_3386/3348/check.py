"""Neutral color curvature and direct four-site work measurements."""

import argparse
import json
import math
from itertools import combinations
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def unit(values):
    values = np.asarray(values, dtype=float)
    return values / np.linalg.norm(values)


FUNDAMENTAL = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 2


def color_multiplets(config):
    colors = FUNDAMENTAL
    exterior = np.array([colors[i] + colors[j] for i, j in combinations(range(4), 2)])
    roots = [p - q for i, p in enumerate(colors) for j, q in enumerate(colors) if i != j]
    adjoint = np.array(roots + [[0, 0, 0]] * 3)
    return [exterior] * config["axis_ring_copies"] + [adjoint] * config["adjoint_ring_copies"]


def curvature(weights, source, hopping):
    return hopping / 8 * (weights.T * np.cos(weights @ source / 4)) @ weights


def band_ground_energy(multiplets, source, hopping):
    """Put the whole holonomy on the last link and fill the lowest dim(R) orbitals."""
    energy = 0.
    filled_gap = math.inf
    for weights in multiplets:
        dimension = len(weights)
        cell = np.zeros((4, dimension, 4, dimension), dtype=complex)
        for site in range(3):
            cell[site, :, site + 1, :] = -hopping * np.eye(dimension)
        cell[3, :, 0, :] = -hopping * np.diag(np.exp(1j * (weights @ source)))
        matrix = cell.reshape(4 * dimension, 4 * dimension)
        spectrum = np.linalg.eigvalsh(matrix + matrix.conj().T)
        energy += np.sum(spectrum[:dimension])
        filled_gap = min(filled_gap, spectrum[dimension] - spectrum[dimension - 1])
    return float(energy), float(filled_gap)


def run(config):
    multiplets = color_multiplets(config)
    weights = np.concatenate(multiplets)
    hopping = config["hopping"]
    inertia = config["meter_inertia"]
    bare = curvature(weights, np.zeros(3), hopping)
    baseline = float(bare[0, 0])
    assert np.allclose(bare, baseline * np.eye(3))
    fourth = np.einsum("ai,aj,ak,al->ijkl", weights, weights, weights, weights)
    ident = np.eye(3)
    invariant = (np.einsum("ij,kl->ijkl", ident, ident)
                 + np.einsum("ik,jl->ijkl", ident, ident)
                 + np.einsum("il,jk->ijkl", ident, ident))
    assert np.array_equal(fourth, 4 * invariant)

    normal = unit(config["blind_direction"])
    first, second = map(unit, config["blind_probes"])
    frame = np.array([first, second, normal])
    assert np.allclose(frame @ frame.T, ident)
    calibration = unit(config["calibration_direction"]) * config["calibration_radius"]
    cal_probes = np.array([unit([1, -1, 0]), [0., 0., 1.]])
    calibration_values = np.diag(cal_probes @ curvature(weights, calibration, hopping) @ cal_probes.T)
    assert abs(calibration_values[0] - calibration_values[1]) < 1e-12
    sixth = [float(np.sum((weights @ normal)**4 * (weights @ p)**2)) for p in [first, second]]
    assert np.allclose(sixth, [14/3, 2])

    records = []
    step = config["energy_step"]
    for radius in config["blind_radii"]:
        source = radius * normal
        k = curvature(weights, source, hopping) / baseline
        projected = frame @ k @ frame.T
        energies = []
        for probe in [first, second]:
            readings = [band_ground_energy(multiplets, source + sign * step * probe, hopping)[0]
                        for sign in [-1, 1]]
            energies.append(readings)
        energy, gap = band_ground_energy(multiplets, source, hopping)
        assert abs(energy + 2 * hopping * np.sum(np.cos(weights @ source / 4))) < 1e-11
        contrast = (sum(energies[0]) - sum(energies[1])) / (baseline * step**2)
        expected = projected[0, 0] - projected[1, 1]
        assert abs(contrast - expected) <= step**2 / 96
        assert np.max(np.abs(projected - np.diag(np.diag(projected)))) < 1e-12
        cosine = math.cos(radius / (4 * math.sqrt(6)))
        assert abs(expected - 2/3 * (1 - cosine)**2 * (1 + cosine)) < 1e-12
        frequencies = np.sqrt(baseline / inertia * np.diag(projected[:2, :2]))
        eigenvalues, eigenvectors = np.linalg.eigh(k)
        records.append({
            "radius": radius,
            "ground_energy": energy,
            "minimum_particle_hole_gap": gap,
            "normalized_curvature_in_a_b_normal_frame": projected.tolist(),
            "normalized_frequencies_a_b": np.sqrt(np.diag(projected[:2, :2])).tolist(),
            "curvature_difference_a_minus_b": expected,
            "direct_four_ground_energies_a_then_b_minus_then_plus": energies,
            "four_energy_normalized_contrast": contrast,
            "constrained_meter_frequencies": frequencies.tolist(),
            "constrained_meter_pi_beat_time": math.pi / abs(frequencies[0] - frequencies[1]),
            "unconstrained_normalized_eigenvalues_ascending": eigenvalues.tolist(),
            "unconstrained_b_probe_squared_overlaps": ((second @ eigenvectors)**2).tolist(),
        })
    truncation = step**2 / 96
    measurement = 4 * config["absolute_error_per_energy"] / (baseline * step**2)
    previous = [FUNDAMENTAL, FUNDAMENTAL, -FUNDAMENTAL, -FUNDAMENTAL,
                multiplets[0], np.zeros((5, 3))]
    coefficient = math.pi * config["periodic_source_coefficient_over_pi"]
    pattern = np.array(config["blind_direction"])
    turns = config["periodic_lattice_extent"] * coefficient / (2 * math.pi)
    assert math.isclose(turns, round(turns))
    comparison = {}
    for name, material in [("two_6_and_15", multiplets), ("round_3347", previous)]:
        charges = np.concatenate(material)
        scale = curvature(charges, np.zeros(3), hopping)[0, 0]
        k = curvature(charges, coefficient * pattern, hopping) / scale
        split = first @ k @ first - second @ k @ second
        comparison[name] = {
            "normalized_curvature_P_minus_Q": split,
            "filled_gap_at_periodic_source": band_ground_energy(material, coefficient * pattern, hopping)[1],
            "filled_gap_at_pi_over_3": band_ground_energy(material, math.pi/3 * pattern, hopping)[1],
        }
    cosine = math.cos(coefficient / 4)
    assert math.isclose(comparison["round_3347"]["normalized_curvature_P_minus_Q"],
                        -(1-cosine)**2 / 3, abs_tol=1e-12)
    return {
        "multiplet_dimensions": [len(p) for p in multiplets],
        "number_of_particles": len(weights),
        "one_body_orbitals": 4 * len(weights),
        "nonzero_weight_entries": int(np.sum(np.any(weights != 0, axis=1))),
        "zero_field_curvature": baseline,
        "zero_field_meter_frequency": math.sqrt(baseline / inertia),
        "calibration_normalized_curvatures": (calibration_values / baseline).tolist(),
        "blind_sixth_mixed_moments_a_b": sixth,
        "blind_leading_curvature_difference_coefficient": (sixth[0]-sixth[1]) / (12*24*4**4),
        "all_source_radius_at_target_uniform_spread":
            (9216 * config["target_uniform_squared_speed_spread"])**.25,
        "work_readout_max_curvature_truncation": truncation,
        "work_readout_max_four_energy_uncertainty": measurement,
        "work_readout_max_combined_error": truncation + measurement,
        "same_source_same_probes_material_comparison": comparison,
        "records": records,
    }


def compare(current, saved):
    if isinstance(current, dict):
        assert current.keys() == saved.keys()
        for key in current:
            compare(current[key], saved[key])
    elif isinstance(current, list):
        assert len(current) == len(saved)
        for x, y in zip(current, saved):
            compare(x, y)
    else:
        assert math.isclose(current, saved, abs_tol=3e-10, rel_tol=2e-9), (current, saved)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((BASE / "inputs.json").read_text(encoding="utf-8")))
    target = BASE / "results.json"
    if args.check:
        compare(result, json.loads(target.read_text(encoding="utf-8")))
        print("3348 finite positive color spectrum and four-work predictions verified")
    else:
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
