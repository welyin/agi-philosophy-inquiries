"""Finite six-ticket thermal supplies, five-plus-one comparator, and old partners."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
DATA = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
WORDS = np.array(list(itertools.permutations(range(6))))
SIGNS = np.array([(-1) ** sum(u > v for i, u in enumerate(w) for v in w[i + 1 :])
                  for w in WORDS])


def root_rate(sources):
    """Contract the actual 720-component singlet, with unequal nondiagonal inputs."""
    amplitudes = SIGNS[:, None] * SIGNS[None, :] / math.factorial(6)
    for slot, density in enumerate(sources):
        indices = WORDS[:, slot]
        amplitudes *= density[indices[:, None], indices[None, :]]
    return float(amplitudes.sum())


def generalized_extremes(ratio):
    def root(lo, hi, near):
        for _ in range(85):
            mid = (lo + hi) / 2
            too_large = mid + 5 * mid ** (-0.2) > 6 * ratio
            if too_large == near:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    return [root(1e-12, 1, False), root(1, 6 * ratio, True)]


def rounded(x):
    return float(f"{x:.13g}")


def calculate():
    energies = np.array(DATA["energies_over_delta"])
    beta = math.log(2)
    thermal = lambda b: np.exp(-b * energies) / np.exp(-b * energies).sum()
    weights = thermal(beta)
    rho = np.diag(weights)
    c = math.sqrt(0.5)
    rotation = np.kron(np.eye(3), [[c, -c], [c, c]])
    sigma = rotation @ rho @ rotation.T
    p_a, p_b, p_mix = [root_rate(row) for row in ([rho] * 6, [sigma] * 6,
                                                   [rho] * 5 + [sigma])]
    ratio = p_mix / (p_a ** (5 / 6) * p_b ** (1 / 6))
    assert np.isclose(p_a, 8 / 9**6, rtol=1e-12, atol=0)
    assert np.isclose(p_b, p_a, rtol=1e-12, atol=0)
    assert np.isclose(ratio, 9 / 8)
    assert np.isclose(p_mix, p_a * np.trace(np.linalg.solve(rho, sigma)) / 6)
    spent = np.dot(energies, sigma.diagonal() - weights)
    assert np.isclose(spent, 4 * (ratio - 1) / 3)
    mean = weights @ energies
    variance = weights @ ((energies - mean) ** 2)
    step = DATA["temperature_scan_step"]
    logp = lambda b: np.log(thermal(b)).sum()
    curvature = logp(beta - step) + logp(beta + step) - 2 * logp(beta)
    # Integrate the independent one-ticket energy variance with a triangle weight.
    grid, quadrature = np.polynomial.legendre.leggauss(24)
    predicted = 0.0
    for direction in [-1, 1]:
        for node, weight in zip(grid, quadrature):
            offset = step * (1 + node) / 2
            prob = thermal(beta + direction * offset)
            var = prob @ (energies - prob @ energies) ** 2
            predicted -= 6 * (step - offset) * var * weight * step / 2
    assert np.isclose(predicted, curvature, atol=1e-13)

    # Project A: in the common Schmidt basis the companion amplitude at row w
    # is the singlet sign times the product of the six preparation amplitudes.
    val = SIGNS * np.sqrt(np.prod(weights[WORDS], axis=1)) / np.sqrt(len(WORDS))
    assert np.isclose(np.vdot(val, val), p_a)
    val /= math.sqrt(p_a)
    omega = SIGNS / math.sqrt(len(WORDS))
    phase_marks = np.array([1, -1, 1, -1, 1, -1])
    companion = abs(omega @ val) ** 2
    scrambled = abs(omega @ (val * phase_marks[WORDS[:, 0]])) ** 2
    dephased = (omega**2) @ (val**2)
    assert np.allclose([companion, scrambled, dephased], [1, 0, 1 / 720])
    energy_words, multiplicities = np.unique(energies[WORDS], axis=0, return_counts=True)
    energy_record_only = np.sum((multiplicities / len(WORDS)) ** 2)
    assert len(energy_words) == 20 and np.isclose(energy_record_only, 1 / 20)
    color_phase = np.exp(2j * np.pi * (WORDS[:, 0] // 2) / 3)
    assert abs(np.mean(color_phase)) < 1e-13
    up_contains_first = energy_words[:, 0] == 0
    color_single_return = abs(np.mean(np.exp(2j * np.pi * np.arange(3) / 3))) ** 2
    selected_up_after_color = np.mean(np.where(up_contains_first, color_single_return, 1))
    assert np.isclose(selected_up_after_color, 0.5)
    relative = DATA["comparison_relative_error"]
    family_error = DATA["family_error"]
    runs = math.ceil(3 * math.log(6 / family_error) / (p_a * relative**2))
    return {
        "thermal_primary_probability": rounded(p_a),
        "rotated_primary_probability": rounded(p_b),
        "five_thermal_one_rotated_probability": rounded(p_mix),
        "normalized_mixed_rate": rounded(ratio),
        "rotation_mean_work_over_delta": rounded(spent),
        "accepted_unrotated_energy_over_delta": 3,
        "rejected_unrotated_mean_energy_over_delta": rounded((6 * mean - 3 * p_a) / (1 - p_a)),
        "initial_six_mean_energy_over_delta": rounded(6 * mean),
        "minus_log_root_rate_second_derivative_beta_delta": rounded(6 * variance),
        "temperature_scan_log_second_difference": rounded(curvature),
        "normalized_relative_eigenvalue_bounds_at_ratio_1p01": [
            rounded(x) for x in generalized_extremes(1.01)],
        "all_ready_batches_per_setting_for_multiplicative_chernoff": runs,
        "ratio_lower_at_simultaneous_five_percent_relative_error": rounded(ratio * .95 / 1.05),
        "companion_given_primary": {"identical_purifications": 1, "single_hidden_phase": 0,
                                     "six_local_energy_bits_copied": "1/20",
                                     "complete_partner_dephasing": "1/720"},
        "two_ready_primary_roots_independent_same_window": rounded(p_a**2),
        "sorted_up_color_root_given_weak_or_color_single_phase": [1, "1/2"],
        "one_common_purified_six_pair_batch_two_roots": rounded(p_a),
        "two_port_ready_and_exact_transfer_given_compatible_companions": rounded(p_a / 6),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = json.dumps(calculate(), indent=2, ensure_ascii=False) + "\n"
    output = HERE / "results.json"
    if args.check:
        assert output.read_text(encoding="utf-8") == payload
    else:
        output.write_text(payload, encoding="utf-8")
    print("2579 primary OK", hashlib.sha256(payload.encode()).hexdigest()[:12])
