"""Turn finite-resolution TPM outcomes into a time-specific original-partner test."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load_material(round_number):
    source = next(HERE.parent.parent.glob("archive_*/" + str(round_number))) / "check.py"
    spec = importlib.util.spec_from_file_location(f"material_{round_number}", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def zero_failure_trials(cap, confidence_tail):
    n = math.ceil(math.log(confidence_tail) / math.log1p(-cap))
    assert -math.expm1(math.log(confidence_tail) / n) <= cap
    assert -math.expm1(math.log(confidence_tail) / (n - 1)) > cap
    return n


def number(value):
    return round(float(value), 12)


def calculate():
    material = load_material(2331)
    basis = load_material(2283).physical_basis()
    identity = np.eye(64)
    hd = 16 * sum((identity + material.physical_swap(k, k + 1)) / 2 for k in [0, 2, 4])
    contacts = sum(material.physical_swap(i, j) / 2 - identity / 4 for i, j in [(0, 2), (2, 4)])
    h0 = basis.conj().T @ (hd + contacts) @ basis
    energies = np.linalg.eigvalsh(h0)
    gap = energies[-1] - energies[0]
    dim = len(energies)
    time = 2 * np.pi
    target = .1
    alpha = .05
    eta = .001
    # L is a separately imposed upper bound on |W-c| for the variance route.
    L = 52.
    m_max = target**2 / (dim * time**2)
    m_quiet = (2 * eta)**2
    fail_variance = (m_max - m_quiet) / (L**2 - m_quiet)
    y_max = target**2 / (2 * dim)
    y_quiet = 2 * np.sin(eta * time)**2
    fail_time = (y_max - y_quiet) / (2 - y_quiet)
    # A nonzero tolerance of 2 eta accepts any calibrated read of a truly zero work.
    m_wider = (4 * eta)**2
    y_wider = 2 * np.sin(2 * eta * time)**2
    wider_variance = (m_max - m_wider) / (L**2 - m_wider)
    wider_time = (y_max - y_wider) / (2 - y_wider)
    # Two-sided conjugation changes the true eigenvectors but no energies.
    # Tilt only the extremal eigenvectors, at twice the allowed variance.
    rare = 2 * m_max / gap**2
    angle = np.arcsin(np.sqrt(rare * dim / 2))
    c, s = np.cos(angle), np.sin(angle)
    mixing = np.eye(dim)
    mixing[np.ix_([0, dim - 1], [0, dim - 1])] = [[c, -s], [s, c]]
    # Work matrix has rows indexed by the actual final eigenstate.
    probability = np.abs(mixing.T)**2 / dim
    work = energies[:, None] - energies[None, :]
    assert abs((probability * work**2).sum() - 2 * m_max) < 1e-13
    evolution = np.diag(np.exp(-1j * time * energies))
    changed_u = mixing @ evolution @ mixing.T
    characteristic = np.sum(probability * np.exp(-1j * time * work))
    np.testing.assert_allclose(characteristic, np.trace(evolution.conj().T @ changed_u) / dim,
                               atol=1e-13)
    # Repeat independently with a genuine auxiliary output outside the five-state inlet.
    extended = np.r_[energies, 57.3]
    coupled = np.eye(dim + 1)
    ix = np.ix_([1, dim], [1, dim])
    coupled[ix] = [[np.cos(.19), -np.sin(.19)], [np.sin(.19), np.cos(.19)]]
    evol6 = np.diag(np.exp(-1j * time * extended))
    real_u = coupled @ evol6 @ coupled.T
    tpm_prob = abs(coupled.T[:, :dim])**2 / dim
    tpm_work = extended[:, None] - energies[None, :]
    G = np.sum(tpm_prob * np.exp(-1j * time * tpm_work))
    U0 = evol6[:, :dim]
    U = real_u[:, :dim]
    np.testing.assert_allclose(np.trace(U0.conj().T @ U) / dim, G, atol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(U-U0, 'fro')**2, 2*dim*(1-G.real), atol=1e-13)
    # A sufficient sample count for a separate bounded second moment, with centered
    # energy in [-26,26]. Other terms and their failure probabilities are not included.
    one_moment_tol = m_max / 4
    moment_n = math.ceil(26**4 * math.log(2 / alpha) / (2 * one_moment_tol**2))
    return {
        "round": 2337,
        "d": dim, "Jt_over_hbar": number(time), "target_operator_distance": target,
        "energy_error_per_read_in_J": eta, "one_sided_test_alpha": alpha,
        "separate_variance_support_assumption_L_in_J": L,
        "universal_variance_threshold_J2": number(m_max),
        "time_phase_score_threshold": number(y_max),
        "TPM_zero_bad_trials_variance_route": zero_failure_trials(fail_variance, alpha),
        "TPM_zero_bad_trials_single_time_phase_route": zero_failure_trials(fail_time, alpha),
        "measured_work_acceptance_window_0_002J_variance_trials": zero_failure_trials(wider_variance, alpha),
        "measured_work_acceptance_window_0_002J_phase_trials": zero_failure_trials(wider_time, alpha),
        "separately_measured_bounded_H_squared_Hoeffding_trials_for_one_term_only": moment_n,
        "five_state_old_reference_diameter_J": number(gap),
        "isospectral_tilt_radians": number(angle),
        "isospectral_work_nonzero_probability": number(rare),
        "isospectral_work_variance_J2": number(np.sum(probability * work**2)),
        "isospectral_op_distance_at_target_time": number(np.linalg.norm(changed_u - evolution, 2)),
        "leaky_case_full_original_Bell": number(abs(G)**2),
        "leaky_case_worst_state_bound": number(np.sqrt(2*dim*(1-G.real))),
        "leaky_case_actual_worst_state": number(np.linalg.norm(U-U0, 2)),
        "measured_trials": 0
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode("utf-8")
    path = HERE / "independent_results.json"
    if args.check:
        if data != path.read_bytes():
            raise SystemExit("2337 independent replay mismatch")
    else:
        with path.open("xb") as file:
            file.write(data)
    print("2337 independent", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
