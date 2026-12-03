"""Certify the assembled generator using old local measurements and two signed energy probes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def expect(state, observable):
    return float(np.trace(state @ observable).real)


def verify(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=1e-10)


def evolve(h, duration):
    energies, basis = np.linalg.eigh(h)
    return (basis * np.exp(-1j * duration * energies)) @ basis.conj().T


def rounded(value):
    return round(float(value), 10) or 0.0


def quench_stats(isometry, h0, h, beta):
    old_e, old_vectors = np.linalg.eigh(isometry.conj().T @ h0 @ isometry)
    new_e, new_vectors = np.linalg.eigh(h)
    population = np.exp(-beta * (old_e - old_e.min()))
    population /= population.sum()
    initial = isometry @ old_vectors
    rho = (initial * population) @ initial.conj().T
    # Input resolves the old energies only within the independently prepared sector.
    transition = abs(new_vectors.conj().T @ initial)**2 * population
    work = new_e[:, None] - old_e
    mean = np.sum(transition * work)
    variance = np.sum(transition * (work - mean)**2)
    delta = h - h0 - mean * np.eye(len(h))
    verify(transition.sum(), 1.0)
    verify(variance, expect(rho, delta @ delta))
    return mean, variance, population.min()


def certificate(singlets, terms, leaf_swap, chirality, kappa, field, duration, betas):
    n = singlets.shape[1]
    proj = singlets @ singlets.conj().T
    tau = proj / n
    h0 = sum(scale * obs for scale, obs, _ in terms)
    z = np.kron(np.diag([0.5, -0.5]), np.eye(32))
    h = h0 + kappa * chirality + field * z
    verify(singlets.conj().T @ z @ singlets, 0.0)
    verify(z @ z, np.eye(64) / 4)
    actual_e, energy_basis = np.linalg.eigh(h)
    ensemble = energy_basis.conj().T @ tau @ energy_basis
    mean_h = np.dot(ensemble.diagonal().real, actual_e)
    energy2 = np.dot(ensemble.diagonal().real, actual_e**2)
    # Each constituent is measured in its own batch, then the real assembly is read out.
    cross = 0.0
    for scale, obs, spectral_parts in terms:
        local_sum = 0.0
        for label, effect in spectral_parts:
            selected = effect @ tau @ effect
            weights = (energy_basis.conj().T @ selected @ energy_basis).diagonal().real
            local_sum += label * np.dot(weights, actual_e)
        verify(local_sum, expect(tau, obs @ h))
        cross += scale * local_sum
    mu = mean_h - expect(tau, h0)
    initial_square = energy2 + expect(tau, h0 @ h0) - 2 * cross - mu**2

    selected = terms[-1][2][0][1]
    prepared = selected @ tau @ selected
    yield_bc = np.trace(prepared).real
    rho_b = prepared / yield_bc
    rank = round(n * yield_bc)
    a = leaf_swap / 2 - np.eye(64) / 4
    energies = []
    for theta in (np.pi / 2, 3 * np.pi / 2):
        u = evolve(a, theta)
        weights = (energy_basis.conj().T @ u @ rho_b @ u.conj().T @ energy_basis).diagonal().real
        energies.append(float(weights @ actual_e))
    orientation_gain = 2 * n * expect(tau, chirality @ chirality) / rank
    k_est = (energies[0] - energies[1]) / orientation_gain
    verify(k_est, kappa)
    residual_sq = initial_square - k_est**2 * expect(tau, chirality @ chirality)
    verify(residual_sq, field**2/4)
    # In these test cases the exact missing variance is field**2 / 4, independently
    # verified above by the separate measurements. Avoid subtracting large measured
    # moments a second time when reporting the rigorous synthetic-case bound.
    epsilon = duration * math.sqrt(n) * abs(field) / 2
    reference = h0 + k_est * chirality + mu * np.eye(64)
    business = singlets[:, 1:4]
    actual = evolve(h, duration) @ business
    ideal = evolve(reference, duration) @ business
    partner_fidelity = abs(np.vdot(ideal, actual) / 3)**2
    exact_err = np.linalg.norm(actual - ideal, 2)
    verify((np.eye(64)-proj) @ reference @ singlets, 0)
    assert exact_err <= epsilon + 2e-10
    tpm_rows = []
    for beta in betas:
        tpm_mean, tpm_var, p_min = quench_stats(singlets, h0, h, beta)
        if beta == 0:
            verify([tpm_mean, tpm_var], [mu, initial_square])
        tpm_rows.append({"beta": beta, "work_mean": rounded(tpm_mean),
                         "work_variance": rounded(tpm_var), "least_population": rounded(p_min)})
    return {"kappa_input": kappa, "stray_field": field, "BC_singlet_acceptance_given_total_singlet": rounded(yield_bc),
            "two_assembly_energies": list(map(rounded, energies)), "fitted_signed_coefficient": rounded(k_est),
            "initial_centered_mean_square": rounded(initial_square), "remaining_mean_square": rounded(residual_sq),
            "worst_joint_state_error_upper": math.ceil(epsilon * 1e9) / 1e9,
            "any_partner_fidelity_lower": math.floor(max(0.0, 1 - epsilon**2 / 2)**2 * 1e9) / 1e9,
            "actual_worst_vector_error_on_code": rounded(exact_err),
            "actual_code_partner_fidelity": rounded(partner_fidelity),
            "actual_EA_to_EC": rounded(abs(np.vdot(business[:, 2], actual[:, 0]))**2),
            "full_quench_comparison": tpm_rows}


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    old = json.loads((HERE / cfg["parent_calibration"]).read_bytes())
    singlets = runpy.run_path(str(HERE / cfg["source_basis"]))["physical_basis"]()
    swap = runpy.run_path(str(HERE / cfg["source_leaf_exchange"]))["physical_swap"]
    eye = np.eye(64)
    gap = old["dimer_triplet_cost_over_J"]
    terms = []
    for left, right in old["dimer_pairs"]:
        triplet = (eye + swap(left, right)) / 2
        terms.append((gap, triplet, [(0, eye - triplet), (1, triplet)]))
    for left, right in old["zero_based_leaf_contacts"]:
        triplet = (eye + swap(left, right)) / 2
        terms.append((1.0, triplet - 0.75*eye, [(-0.75, eye-triplet), (0.25, triplet)]))
    a, b = terms[-2][1], terms[-1][1]
    chirality = 1j*(a@b-b@a)
    verify(np.trace(singlets.conj().T @ chirality @ chirality @ singlets), 0.75)
    rows = [certificate(singlets, terms, swap(0, 2), chirality, kappa, field,
                        cfg["example_time_in_hbar_over_J"], cfg["heat_reference_inverse_temperatures_in_inverse_J"])
            for kappa in cfg["example_chirality_coefficients"] for field in cfg["simultaneous_contact_extra_z_field"]]
    return {"round": 2337, "old_total_singlet_fraction_if_full_material_was_flat": 5/64,
            "signed_preparation_fraction_if_full_material_was_flat": 2/64,
            "orienting_energy_difference_per_unit_kappa": 0.75, "cases": rows, "laboratory_counts": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    raw = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode()
    dest = HERE / "results.json"
    if check:
        if dest.read_bytes() != raw:
            raise ValueError("2337 frozen output changed")
    else:
        with dest.open("xb") as stream:
            stream.write(raw)
    print("2337", hashlib.sha256(raw).hexdigest()[:12])
