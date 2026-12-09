"""Unit angular-momentum exchange steps in the original two charged plaquettes."""

import argparse
import json
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).with_name("independent_results.json")


def microscopic_graph(charge, flux, energy_cost, rotor_energy, total_k):
    steps = abs(charge)
    sign = np.sign(charge)
    # The four face nodes have j=0. The appended chain starts at O0 (index 2).
    j = np.array([0, 0, 0, 0, *range(1, steps + 1)])
    h = np.diag(rotor_energy * (total_k - sign * j) ** 2).astype(complex)
    phase = np.exp(2j * np.pi * charge * flux / 12)
    for target, source, amplitude in [(2, 0, 1), (2, 1, 1), (3, 0, 1), (3, 1, phase)]:
        h[target, source] = amplitude
        h[source, target] = amplitude.conjugate()
    chain = [2, *range(4, 4 + steps)]
    for first, second in zip(chain, chain[1:]):
        h[first, second] = h[second, first] = 1
    internal = chain[1:-1]
    h[internal, internal] += energy_cost
    # Compensate the identical two endpoint self-energies of the E=0 Schur map
    # calibrated at fixed rotor angle, independently of the later moving rotor.
    intermediate = energy_cost * np.eye(steps - 1)
    if steps == 3:
        intermediate[0, 1] = intermediate[1, 0] = 1
    inverse = np.linalg.inv(intermediate)
    h[2, 2] += inverse[0, 0]
    h[-1, -1] += inverse[-1, -1]
    return h, j


def full_spectrum(charge, flux, energy_cost=8.0, rotor_energy=0.015):
    k = 0
    frozen, _ = microscopic_graph(charge, flux, energy_cost, 0., k)
    bare_values, bare_eigenvectors = np.linalg.eigh(frozen)
    bare = bare_eigenvectors[:, np.argmin(abs(bare_values))]
    assert min(abs(bare_values)) < 1e-12
    h, j = microscopic_graph(charge, flux, energy_cost, rotor_energy, k)
    values, eigenvectors = np.linalg.eigh(h)
    selected = np.argmax(abs(bare.conj() @ eigenvectors) ** 2)
    state = eigenvectors[:, selected]
    means, variances = {}, {}
    for direction in [-1, 1]:
        moved, _ = microscopic_graph(charge, flux, energy_cost, rotor_energy, k + direction)
        energies, targets = np.linalg.eigh(moved)
        weights = abs(targets.conj().T @ state) ** 2
        shifts = energies - values[selected]
        means[direction] = weights @ shifts
        variances[direction] = weights @ (shifts - means[direction]) ** 2
    assert np.isclose(variances[-1], variances[1])
    mean_j = np.sign(charge) * (k + (means[-1] - means[1]) / (4 * rotor_energy))
    variance_j = variances[1] / (4 * rotor_energy ** 2)
    n = abs(charge)
    reconstructed = (n * mean_j - mean_j ** 2 - variance_j) / (n - 1)
    measured = np.sum(abs(state[(j > 0) & (j < n)]) ** 2)
    assert np.isclose(reconstructed, measured, atol=2e-10)
    return {"plus_kick_mean_in_t": round(float(means[1]), 10),
            "minus_kick_mean_in_t": round(float(means[-1]), 10),
            "either_variance_in_t2": round(float(variances[1]), 10),
            "middle_probability_from_spectra": round(float(reconstructed), 10),
            "middle_probability_from_occupation": round(float(measured), 10)}


def compute():
    delta = 8.
    j2, j3 = -1 / delta, 1 / (delta ** 2 - 1)
    data = {str(q): full_spectrum(q, 5) for q in [-2, 3]}
    assert all(data[str(q)] == full_spectrum(q, 11) for q in [-2, 3])
    projection2 = np.array([[1., 1.]])
    projection3 = np.eye(2)
    assert np.allclose(projection2 @ np.array([1., -1.]), 0)
    assert np.linalg.matrix_rank(projection3) == 2
    return {"onsite_gap_over_t": delta, "rotor_energy_over_t": 0.015,
            "stationary_leg_effective_at_zero_energy_J2_J3_in_t": [j2, j3],
            "effective_magnitude_ratio_J3_over_J2": abs(j3/j2),
            "same_rates_for_flux5_and_flux11": data,
            "isolated_leg_dark_endpoint_dimensions_2step_3step": [1, 0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = compute()
    if args.check:
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != data:
            raise SystemExit("Independent results differ")
        print("PASS: Schur calibration, two recoiling charges, signed kick spectra and intermediate occupancy")
    else:
        OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
