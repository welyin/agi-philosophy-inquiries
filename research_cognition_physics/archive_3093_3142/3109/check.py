"""Fixed-momentum XXZ spectra and continuum linear response. No SciPy needed."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).parent


def translate(state, length):
    return ((state << 1) & ((1 << length) - 1)) | (state >> (length - 1))


def sector_edges(length, occupation, k_index, anisotropy):
    """Local bond flips in an orthonormal translation-orbit basis."""
    states = (sum(1 << j for j in js) for js in itertools.combinations(range(length), occupation))
    lookup = {}
    representatives = []
    periods = []
    for state in states:
        if state in lookup:
            continue
        orbit = [state]
        rotated = translate(state, length)
        while rotated != state:
            orbit.append(rotated)
            rotated = translate(rotated, length)
        keep = (len(orbit) * k_index) % length == 0
        index = len(representatives) if keep else -1
        if keep:
            representatives.append(state)
            periods.append(len(orbit))
        for offset, member in enumerate(orbit):
            lookup[member] = (index, offset)
    rows, cols, entries = [], [], []
    phases = np.exp(2j * np.pi * k_index * np.arange(length) / length)
    for i, state in enumerate(representatives):
        walls = 0
        for site in range(length):
            bond = (1 << site) | (1 << ((site + 1) % length))
            if (state & bond) in (0, bond):
                continue
            walls += 1
            dest, offset = lookup[state ^ bond]
            if dest >= 0:
                rows.append(dest)
                cols.append(i)
                entries.append(0.5 * math.sqrt(periods[i] / periods[dest]) * phases[offset])
        rows.append(i)
        cols.append(i)
        entries.append(anisotropy * (length / 4 - walls / 2))
    return len(representatives), np.asarray(rows), np.asarray(cols), np.asarray(entries)


def lowest(edges):
    size, row, col, entries = edges

    def apply(vec):
        terms = entries * vec[col]
        return (np.bincount(row, weights=terms.real, minlength=size) +
                1j * np.bincount(row, weights=terms.imag, minlength=size))

    if size <= 180:
        mat = np.zeros((size, size), dtype=complex)
        np.add.at(mat, (row, col), entries)
        assert np.max(np.abs(mat - mat.conj().T)) < 1e-11
        energy, vectors = np.linalg.eigh(mat)
        residual = np.linalg.norm(apply(vectors[:, 0]) - energy[0] * vectors[:, 0])
        return float(energy[0]), float(residual)

    rng = np.random.default_rng(3109)
    initial = rng.normal(size=size) + 1j * rng.normal(size=size)
    vec = initial / np.linalg.norm(initial)
    old = np.zeros_like(vec)
    basis, diagonal, links = [], [], []
    last_beta = 0.
    for step in range(120):
        basis.append(vec)
        remainder = apply(vec) - last_beta * old
        alpha = float(np.vdot(vec, remainder).real)
        remainder -= alpha * vec
        for direction in basis:
            remainder -= np.vdot(direction, remainder) * direction
        diagonal.append(alpha)
        beta = float(np.linalg.norm(remainder))
        if step >= 28 and step % 6 == 0:
            tri = np.diag(diagonal) + np.diag(links, 1) + np.diag(links, -1)
            energies, vectors = np.linalg.eigh(tri)
            if beta * abs(vectors[-1, 0]) < 2e-10:
                gs = np.asarray(basis).T @ vectors[:, 0]
                residual = float(np.linalg.norm(apply(gs) - energies[0] * gs))
                assert residual < 1e-8
                return float(energies[0]), residual
        links.append(beta)
        old, vec, last_beta = vec, remainder / beta, beta
    raise RuntimeError("Ritz pair did not converge")


def probe_ring(length, delta, velocity):
    energies = []
    for occupation, momentum in [(length // 2, 0), (length // 2 - 2, length // 2 - 2)]:
        pair = lowest(sector_edges(length, occupation, momentum, delta))
        energies.append(pair[0])
    return {"sites": length, "p_over_2pi_times_L": length // 2 - 2,
            "ground_energy_in_J": energies[0], "heldout_sector_energy_in_J": energies[1],
            "scaled_gap": length * (energies[1] - energies[0]) / (2 * math.pi * velocity)}


def compute(inputs):
    assert inputs["xxz_exchange"] == 1
    delta = inputs["xxz_anisotropy"]
    gamma = math.acos(delta)
    velocity = math.pi * math.sin(gamma) / (2 * gamma)
    k = math.pi / (2 * (math.pi - gamma))
    window = []
    for radius in inputs["radii"]:
        exponent = (radius - 1.) ** 2 / radius
        needed_drop = math.log10(inputs["initial_response"] / inputs["target_response"])
        window.append({"K": radius, "linear_irrelevance_exponent": exponent,
                       "remaining_response": inputs["initial_response"] * inputs["energy_ratio"] ** -exponent,
                       "energy_decades_needed": needed_drop / exponent if exponent else None})
    rings = [probe_ring(length, delta, velocity) for length in inputs["lengths"]]
    assert abs(rings[-1]["scaled_gap"] - (k + 1/k)) < abs(rings[0]["scaled_gap"] - (k + 1/k))
    first, second, third = rings
    length_variables = [row["sites"] ** -2 for row in rings]
    x1, x2, x3 = length_variables
    slope = (second["scaled_gap"] - first["scaled_gap"]) / (x2 - x1)
    finite_prediction = first["scaled_gap"] + slope * (x3 - x1)
    return {"xxz_bulk_velocity": velocity, "K_from_bulk_anisotropy": k,
            "continuum_relative_source_dimension": k + 1/k, "finite_ring_levels": rings,
            "two_rings_predict_last_with_1_over_L_squared": finite_prediction,
            "two_ring_extrapolation_minus_exact_continuum": first["scaled_gap"] - slope * x1 - (k + 1/k),
            "linear_window": window}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return float(format(value, ".9g")) if isinstance(value, float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = rounded(compute(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))))
    target = ROOT / "results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == values
        print("3109 finite-size spectra and relative-metric source slope verified")
    else:
        target.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")

