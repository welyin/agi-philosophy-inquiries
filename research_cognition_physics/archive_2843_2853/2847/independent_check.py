"""Independent spectral, instrument and colour checks for the registered four-arm test."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
HBAR = 6.582119569e-25
Q = 0.1
GAP = 0.2
H = 1.0e-20
G = math.exp(0.5) * H
K = 4


def laguerre_at_one(n, j):
    return sum((-1)**k * math.comb(n + j, n - k) / math.factorial(k)
               for k in range(n + 1))


def pulse(j):
    return math.pi * math.sqrt(math.factorial(j)) / (2 * H)


def stay(n, j):
    if n < j:
        return 1.0
    factor = math.sqrt(math.factorial(n - j) / math.factorial(n))
    angle = H * factor * laguerre_at_one(n - j, j) * pulse(j)
    return math.cos(angle)**2


def singlet_basis():
    perms = list(itertools.permutations(range(3)))
    epsilon = {p: (-1)**sum(x > y for i, x in enumerate(p) for y in p[i+1:])
               for p in perms}
    contractions = np.zeros((3**5, 4))
    for k, word in enumerate(itertools.product(range(3), repeat=5)):
        for i in range(4):
            if word[i] == word[4]:
                remainder = tuple(word[j] for j in range(4) if j != i)
                contractions[k, i] = epsilon.get(remainder, 0)
    basis, sv, _ = np.linalg.svd(contractions, full_matrices=False)
    assert np.count_nonzero(sv > 1.e-10) == 3
    return basis[:, :3]


def main():
    ground = (1 - Q)**4
    weights = [(1 - Q) * Q**n * math.prod(stay(n, j) for j in range(1, K+1))
               for n in range(30)]
    assert max(weights[1:K+1]) < 1.e-29
    per_arm_tail = math.fsum(weights[K+1:])
    cap = 12
    registered_tail = math.fsum(weights[K+1:cap+1])/(1-Q**(cap+1))
    assert 0 <= per_arm_tail <= Q**(K+1)
    times = [pulse(j) for j in range(1, K+1)]
    # In the interaction picture the coupling is periodic and norm <= G.
    # Its mean-subtracted primitive is bounded by 2 G times one period.
    # Integration by parts against the two unitaries yields this bound.
    osc = [4*math.pi*G/GAP*(1 + 2*G*t) for t in times]
    # A deliberately loose half trace norm comparison. Treat any read error
    # as failure, retaining the common classical flag rather than a free reset.
    arm_error = math.fsum(osc) + sum(times)*(3.e-27+1.e-27+5.e-30)
    arm_error += K*(1.e-6 + 2.e-7)
    all_error = 4*arm_error
    p_lower = ground - all_error
    conditional_wrong = (4*Q**(K+1) + all_error)/p_lower

    basis = singlet_basis()
    old = basis / math.sqrt(3)
    blank = basis[:, 0]
    tensor = np.einsum('ia,j->ija', old, blank).reshape((3,)*11)
    for i in range(5):
        tensor = np.swapaxes(tensor, i, i+5)
    target = np.einsum('i,ja->ija', blank, old).reshape((3,)*11)
    assert np.max(abs(tensor - target)) < 1.e-14
    assert conditional_wrong < 2.e-4 and p_lower > .65
    return {
        "tested_arms": 4,
        "ideal_thermal_weight_rejected_for_each_of_n_1_to_4": True,
        "ideal_accepted_excited_joint_probability_per_arm_truncated_after_29": per_arm_tail,
        "absolute_omitted_thermal_mass_after_29_at_most": Q**30,
        "four_arm_ideal_ground_prior": ground,
        "registered_cap_excited_joint_probability_per_arm": registered_tail,
        "registered_cap_ideal_ground_probability_all_four": ground/(1-Q**(cap+1))**4,
        "pulse_seconds": [t*HBAR for t in times],
        "parallel_pulse_and_read_time_seconds": sum(times)*HBAR+K*.5e-6,
        "conservative_period_averaging_error_per_arm": sum(osc),
        "conservative_four_arm_instrument_error": all_error,
        "four_arm_pass_lower": p_lower,
        "conditioned_excited_population_upper": conditional_wrong,
        "five_sequential_swap_seconds": 5*math.pi*HBAR/(2.e-15),
        "partner_dimension": 3,
        "logical_singlet_dimension": basis.shape[1],
        "whole_word_exchange_max_amplitude_error": float(np.max(abs(tensor-target))),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = main()
    file = ROOT / "independent_results.json"
    if args.check:
        recorded = json.loads(file.read_text(encoding="utf8"))
        assert data.keys() == recorded.keys()
        for key, value in data.items():
            assert np.allclose(value, recorded[key], rtol=1.e-12, atol=1.e-30), key
    else:
        file.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(json.dumps(data))
