"""Exchange records, finite thermal work and the phase lost in a four-port record."""
import argparse
from itertools import combinations
import json
from math import log, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def close(first, second, tol=1e-10):
    np.testing.assert_allclose(first, second, atol=tol, rtol=tol)


def four_port(phase):
    hadamard = np.array([[1.0, 1.0], [1.0, -1.0]]) / sqrt(2)
    swap = np.eye(4)[[0, 2, 1, 3]]
    controlled_phase = np.diag([1, 1, 1, np.exp(1j * phase)])
    return swap @ np.kron(np.eye(2), hadamard) @ controlled_phase @ np.kron(hadamard, np.eye(2))


def exterior_coefficient(old, new, unitary, order):
    coefficient = 0.0
    labels = list(combinations(range(len(old)), order))
    for final in labels:
        for initial in labels:
            minor = np.linalg.det(unitary[np.ix_(final, initial)])
            coefficient += np.prod(new[list(final)]) * np.prod(old[list(initial)]) * abs(minor) ** 2
    return float(coefficient)


def coefficients_from_single_records(old, new, transitions):
    determinant = float(np.prod(old) * np.prod(new))
    first = float(new @ transitions @ old)
    complement = float(determinant * ((1 / new) @ transitions @ (1 / old)))
    return first, complement, determinant


def fidelity_from_coefficients(coefficients):
    polynomial = [1] + [(-1) ** order * value for order, value in enumerate(coefficients, start=1)]
    roots = np.roots(polynomial)
    close(roots.imag, 0)
    assert np.min(roots.real) > 0
    return float(np.sum(np.sqrt(roots.real)) ** 2)


def direct_squared_fidelity(old, new, unitary):
    amplitudes = np.sqrt(new)[:, None] * unitary * np.sqrt(old)[None, :]
    return float(np.sum(np.linalg.svd(amplitudes, compute_uv=False)) ** 2)


def finite_source_fidelity(old, new, unitary, width):
    # Two visits can draw on the same rail. The two lower rungs are physical space.
    train = np.zeros(width + 2)
    train[2:] = 1 / sqrt(width)
    lowered = np.zeros_like(train)
    lowered[:-1] = train[1:]
    overlap = np.vdot(np.kron(lowered, train), np.kron(train, lowered)).real
    close(overlap, (1 - 1 / width) ** 2)
    ideal = (unitary * old[None, :]) @ unitary.conj().T
    actual = overlap * ideal + (1 - overlap) * np.diag(ideal.diagonal())
    close(actual.diagonal(), abs(unitary) ** 2 @ old)
    matrix = np.sqrt(new)[:, None] * actual * np.sqrt(new)[None, :]
    return float(np.sqrt(np.linalg.eigvalsh(matrix)).sum() ** 2)


def two_uses_of_store(unitary, initial, separate_stores):
    """Coherently add paths only if the two output labels and all store addresses coincide."""
    size = unitary.shape[0]
    amplitudes = {}
    i, l = initial
    for first, second, sign in ((i, l, 1), (l, i, -1)):
        for j in range(size):
            for k in range(size):
                if separate_stores:
                    address = (first, j, second, k)
                else:
                    address = (tuple(sorted((first, second))), tuple(sorted((j, k))))
                key = (j, k, address)
                amplitudes[key] = amplitudes.get(key, 0) + sign * unitary[j, first] * unitary[k, second] / sqrt(2)
    probabilities = np.zeros((size, size))
    for (j, k, _), amplitude in amplitudes.items():
        probabilities[min(j, k), max(j, k)] += abs(amplitude) ** 2
    close(probabilities.sum(), 1)
    return probabilities


def lower_dimensions(rng):
    maximum_error = 0.0
    for dimension in (2, 3):
        for _ in range(40):
            old, new = (rng.dirichlet(np.ones(dimension) * 2) for _ in range(2))
            raw = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
            unitary, _ = np.linalg.qr(raw)
            first, complement, determinant = coefficients_from_single_records(old, new, abs(unitary) ** 2)
            coeffs = [first, determinant] if dimension == 2 else [first, complement, determinant]
            error = abs(fidelity_from_coefficients(coeffs) - direct_squared_fidelity(old, new, unitary))
            maximum_error = max(maximum_error, error)
    assert maximum_error < 1e-10
    return 80


def audit(data):
    old = np.array(data["old_gibbs_probabilities"])
    new = np.array(data["new_gibbs_probabilities"])
    beta = data["beta"]
    old_energy, new_energy = -np.log(old) / beta, -np.log(new) / beta
    cases = []
    baseline = None
    max_log_difference = 0.0
    for multiple in data["phases_in_units_of_pi"]:
        u = four_port(pi * multiple)
        close(u.conj().T @ u, np.eye(len(old)))
        transition = abs(u) ** 2
        close(transition, 0.25)
        joint = transition * old[None, :]
        # Record in order (final energy outcome j, initial outcome i, fresh bath level k).
        full_log = joint[:, :, None] * new[None, None, :]
        work = new_energy[:, None] - old_energy[None, :]
        heat_to_bath = new_energy[:, None] - new_energy[None, :]
        if baseline is None:
            baseline = full_log.copy()
        close(full_log, baseline)
        max_log_difference = max(max_log_difference, float(np.max(abs(full_log - baseline))))
        close(full_log.sum(), 1)
        close(work[:, :, None] - heat_to_bath[:, None, :],
              np.broadcast_to(new_energy[None, None, :] - old_energy[None, :, None], full_log.shape))
        mean_work = float(np.sum(joint * work))
        mean_heat = float(np.sum(full_log * heat_to_bath[:, None, :]))
        relative_entropy = float(old @ np.log(old) - (transition @ old) @ np.log(new))
        close(relative_entropy, beta * mean_work)
        first, complement, determinant = coefficients_from_single_records(old, new, transition)
        second = exterior_coefficient(old, new, u, 2)
        close([first, complement, determinant], [exterior_coefficient(old, new, u, k) for k in (1, 3, 4)])
        fidelity = direct_squared_fidelity(old, new, u)
        close(fidelity, fidelity_from_coefficients([first, second, complement, determinant]))
        pair_return = abs(np.linalg.det(u[:2, :2])) ** 2
        close(pair_return, (1 - np.cos(pi * multiple)) / 8)
        width = data["coherent_occupations_per_work_rail"]
        visibility = (1 - 1 / width) ** 2
        fixed_input = np.outer(u[:, 0], u[:, 0].conj())
        reduced_fixed_input = visibility * fixed_input + (1 - visibility) * np.diag(fixed_input.diagonal())
        fixed_input_purity = np.trace(reduced_fixed_input @ reduced_fixed_input).real
        close(fixed_input_purity, (1 + 3 * visibility**2) / 4)
        effective_old = visibility * old + (1 - visibility) / len(old)
        pair_tally = 0.0
        for i, l in combinations(range(len(old)), 2):
            shared_output = two_uses_of_store(u, (i, l), separate_stores=False)
            close(np.diag(shared_output), 0)
            for j, k in combinations(range(len(new)), 2):
                close(shared_output[j, k], abs(np.linalg.det(u[np.ix_((j, k), (i, l))])) ** 2)
                pair_tally += effective_old[i] * effective_old[l] * new[j] * new[k] * shared_output[j, k]
        single_first, single_third, single_last = coefficients_from_single_records(effective_old, new, transition)
        reconstructed = fidelity_from_coefficients([single_first, pair_tally, single_third, single_last])
        close(reconstructed, finite_source_fidelity(old, new, u, width))
        private_pair = two_uses_of_store(u, (0, 1), separate_stores=True)[0, 1]
        close(private_pair, 0.125)
        cases.append({
            "phase_over_pi": multiple, "squared_fidelity_before_final_readout": round(fidelity, 9),
            "finite_source_squared_fidelity": round(reconstructed, 9),
            "private_ordered_stores_pair_01_to_01": round(float(private_pair), 9),
            "weighted_pair_coefficient_e2": round(second, 12), "pair_01_to_01": round(float(pair_return), 9)
        })
    assert cases[-1]["squared_fidelity_before_final_readout"] - cases[0]["squared_fidelity_before_final_readout"] > 0.1
    assert cases[-1]["finite_source_squared_fidelity"] > cases[0]["finite_source_squared_fidelity"] + 0.01
    old_pair_weight = sum(old[i] * old[j] for i, j in combinations(range(4), 2))
    outputs = [new[i] * new[j] for i, j in combinations(range(4), 2)]
    n_trials, alpha = data["pair_trials_if_accepted"], data["pair_interval_failure_probability"]
    margin = float(old_pair_weight * (max(outputs) - min(outputs)) * sqrt(log(2 / alpha) / (2 * n_trials)))
    separation = cases[-1]["weighted_pair_coefficient_e2"] - cases[0]["weighted_pair_coefficient_e2"]
    assert separation > 2 * margin
    diagonal_final_population = transition @ old
    post_readout_fidelity = float(np.sum(np.sqrt(new * diagonal_final_population)) ** 2)
    product = data["independent_binary_preparations"]
    product_old, product_new = (np.kron(*product[key]) for key in ("old", "new"))
    product_fidelities = [direct_squared_fidelity(product_old, product_new, four_port(phase)) for phase in (0, pi)]
    h2 = np.array([[1., 1.], [1., -1.]]) / sqrt(2)
    # SWAP at output sends old bit b to new bit 1-b.
    product_prediction = np.prod([direct_squared_fidelity(
        np.array(product["old"][bit]), np.array(product["new"][1-bit]), h2) for bit in (0, 1)])
    close(product_prediction, product_fidelities[0])
    assert abs(product_fidelities[0] - product_fidelities[1]) > 0.05
    return {
        "qubit_qutrit_numerical_crosschecks": lower_dimensions(np.random.default_rng(data["test_seed"])),
        "common_64_branch_probabilities_max_difference": round(max_log_difference, 14),
        "mean_work_in_declared_energy_units": round(mean_work, 9),
        "mean_heat_to_swap_partner": round(mean_heat, 9),
        "relative_entropy_before_readout": round(relative_entropy, 9),
        "squared_fidelity_after_final_readout_if_record_ignored": round(post_readout_fidelity, 9),
        "e1_e3_e4_from_public_records": [round(x, 14) for x in (first, complement, determinant)],
        "candidate_phases": cases,
        "two_independent_binary_gibbs_sources_F_at_zero_and_pi": [round(x, 9) for x in product_fidelities],
        "independent_identical_fixed_input_swap_expectation": round(float(fixed_input_purity), 10),
        "e2_single_interval_hoeffding_radius": round(margin, 10),
        "e2_extreme_phase_separation": round(separation, 10)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = audit(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    target = HERE / "results.json"
    if args.check:
        assert result == json.loads(target.read_text(encoding="utf-8"))
        print("2207 finite exchange, Gibbs ledger and dimension threshold verified")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
