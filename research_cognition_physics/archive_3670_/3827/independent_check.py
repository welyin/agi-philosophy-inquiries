"""Midpoint causal cut, missing physical key, late independent Fourier challenge."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def tidy(value):
    return round(float(np.real(value)), 12)


def projector(vector):
    return np.outer(vector, vector.conj())


def output(matrix, d):
    # Basis order is reference, then payload. Normalized Choi vector.
    return matrix.T.reshape(-1) / math.sqrt(d)


def two_basis_scores(operators, target, bases):
    count = len(operators)
    return [tidy(sum(np.mean(abs(np.diag(b.conj().T @ target.conj().T @ u @ b))**2)
                     for u in operators) / count) for b in bases]


def calculate(data):
    d = len(data["basis"])
    assert read(HERE / data["rail_registration"])["single_particle_basis"] == data["basis"]
    basis = np.eye(d)
    omega = np.exp(2j*np.pi/d)
    z = np.diag(omega ** np.arange(d))
    x = np.roll(basis, 1, axis=0)
    fourier = omega ** np.outer(np.arange(d), np.arange(d)) / math.sqrt(d)
    keys = [np.linalg.matrix_power(x, a) @ np.linalg.matrix_power(z, b)
            for a in range(d) for b in range(d)]
    midpoint = sum(projector(output(key, d)) for key in keys) / len(keys)
    product_error = np.linalg.norm(midpoint - np.eye(d*d)/d**2, ord=2)
    assert product_error < 1e-12
    challenges = {f"X{a}Z{b}": keys[a*d+b] for a in range(d) for b in range(d)}
    challenges["Fourier"] = fourier
    scores = {}
    for name, gate in challenges.items():
        corrected = [key.conj().T @ gate @ key for key in keys]
        target = output(gate, d)
        joint = sum(projector(output(u, d)) for u in corrected) / len(corrected)
        fidelity = tidy(target.conj() @ joint @ target)
        zscore, fscore = two_basis_scores(corrected, gate, [basis, fourier])
        if name == "Fourier":
            assert np.allclose(joint, np.eye(d*d)/d**2)
        else:
            assert abs(fidelity-1) < 1e-12
        scores[name] = {"partner_fidelity":fidelity, "basis_correct_Z":zscore,
                        "basis_correct_F":fscore}
    example = data["example"]
    p = example["acceptance_probability"]
    k = example["schmidt_ceiling"]
    f = example["accepted_fidelity"]
    threshold = k/d
    fraction = p * (f - threshold) / (1 - threshold)
    bad = example["upper_fraction_with_untrusted_bypass"]
    valid_weight = max(0, fraction - bad)
    # Explicit saturator: uniform rank-two maximally entangled diagonal pairs.
    phi = output(basis, d)
    pairs = []
    assert (d, k) == (3, 2)
    for left in range(d):
        for right in range(left+1, d):
            vector = (np.kron(basis[left], basis[left]) + np.kron(basis[right], basis[right])) / np.sqrt(2)
            assert np.linalg.matrix_rank(vector.reshape(d,d)) == k
            pairs.append(projector(vector))
    rank_two = sum(pairs) / len(pairs)
    rho_success = fraction*projector(phi) + (p-fraction)*rank_two
    assert np.isclose(np.trace(rho_success), p)
    assert np.isclose(phi.conj() @ rho_success @ phi, p*f)
    assert np.allclose(rho_success.reshape(d,d,d,d).trace(axis1=1, axis2=3), p*basis/d)
    chance = data["fourier_challenge"]
    bias = chance["maximum_total_probability_bias_per_law"]
    decision = chance["decision_threshold"]
    gap = min(1-bias-decision, decision-(1/d+bias))
    trials = math.ceil(math.log(2/chance["two_laws_total_error_bound"])/(2*gap**2))
    return {"midpoint_product_operator_error":tidy(product_error), "midpoint_local_TP_recovery_fidelity":tidy(1/d**2),
            "keyed_return_at_A":scores,
            "loss_and_causal_cut":{"flagged_overlap_all_starts":tidy(p*f), "flagged_probability":p,
                "rank_limited_overlap_ceiling_all_starts":tidy(p*threshold),
                "minimum_high_Schmidt_weight_in_any_decomposition":tidy(fraction),
                "minimum_trusted_high_weight_among_all_starts":tidy(valid_weight),
                "minimum_high_weight_within_trusted_component":tidy(valid_weight/(1-bad)),
                "explicit_saturating_midpoint_accepted_overlap":tidy(phi.conj()@rho_success@phi)},
            "late_Fourier_two_named_laws":{"one_setting_independent_starts":trials,
                "sum_of_error_probability_upper_bounds":tidy(2*math.exp(-2*trials*gap**2)),
                "post_bias_gap_each_side":tidy(gap)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(read(HERE / "independent_inputs.json"))
    path = HERE / "independent_results.json"
    if args.check:
        assert result == read(path)
        print("3827 independent: verified")
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
