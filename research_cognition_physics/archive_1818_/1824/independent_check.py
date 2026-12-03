"""Independent fair-bit, clock and ancestor checks for the registered 2/7 flag."""
import argparse
import hashlib
import json
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PORTS = ROOT / "猜想" / "知行闭环的分化与物质生成猜想" / "闭环分化验证"
sys.path.insert(0, str(PORTS))
from quantum_consensus_dispatch import inherited_state, local_sample  # noqa: E402
from quantum_recursive_ports import ENCODE, READY  # noqa: E402


TARGET = Fraction(2, 7)
TRUE_WORDS = (1, 2)
RESULT = HERE / "independent_results.json"


def gate_check():
    identity = np.eye(2)
    minus_iy = np.array([[0., -1.], [1., 0.]])
    k = ENCODE.reshape(2, 2, 2).transpose(1, 0, 2)
    for outcome in range(2):
        expected = (identity, minus_iy)[outcome] / np.sqrt(2)
        np.testing.assert_allclose(k[outcome], expected, atol=1e-14, rtol=0)

    # All input columns, hence all coherences with any spectator.
    for word in product(range(2), repeat=6):
        branch = identity
        for bit in word:
            branch = k[bit] @ branch
        expected = np.linalg.matrix_power(minus_iy, sum(word)) / 8
        np.testing.assert_allclose(branch, expected, atol=1e-14, rtol=0)
        np.testing.assert_allclose(branch.T @ branch, identity / 64, atol=1e-14, rtol=0)

    # Original, separately admitted, corrected gate on three occupied descendants.
    corrected = local_sample()
    inherited, code = inherited_state()
    prepared = np.einsum("ima,jnc,kob,acbx->ijkmnox",
                         corrected, corrected, corrected, inherited)
    expected = np.einsum("ia,jc,kb,acbx->ijkx", READY, READY, READY, code)
    for word in product(range(2), repeat=3):
        np.testing.assert_allclose(prepared[(slice(None),) * 3 + word],
                                   expected / np.sqrt(8), atol=1e-13, rtol=0)
    return {"birth_Kraus_six_bit_histories": 64,
            "three_occupied_descendants_corrected_branches": 8}


def word_counts():
    # Rejection leaves 111, toggling parity. Conditioned on success, the
    # parity of the number of rejected words is odd with probability 1/9.
    reject = Fraction(1, 8)
    retry_odd = reject / (1 + reject)
    odds = []
    for flag in (0, 1):
        accepted = [j for j in range(7) if (j in TRUE_WORDS) == bool(flag)]
        raw = Fraction(sum(j.bit_count() % 2 for j in accepted), len(accepted))
        odds.append(raw * (1 - retry_odd) + (1 - raw) * retry_odd)
    total_odd = (1 - TARGET) * odds[0] + TARGET * odds[1]
    assert (odds[0], odds[1], total_odd) == (Fraction(4, 15), Fraction(8, 9), Fraction(4, 9))
    return odds, total_odd


def stopping_tables():
    output = {}
    for n in range(1, 13):
        size = 2 ** n
        approximation = Fraction(round(TARGET * size), size)
        lower = Fraction(size % 7, size)
        assert lower == Fraction(1, 8 ** (n // 3))
        output[str(n)] = {
            "sharp_fixed_budget_TV": str(abs(approximation - TARGET)),
            "sharp_unresolved_any_exact_sampler": str(Fraction(1, size)),
            "sharp_unresolved_output_independent_of_public_time": str(lower)}
        # Count actual stopping prefixes, including all refinements at depth n.
        if n % 3 == 0:
            buckets = {}
            for bits in product(range(2), repeat=n):
                for i in range(0, n, 3):
                    tag = 4*bits[i] + 2*bits[i+1] + bits[i+2]
                    if tag != 7:
                        event = (i+3, tag in TRUE_WORDS)
                        buckets[event] = buckets.get(event, 0) + 1
                        break
            assert size - sum(buckets.values()) == 1
            for t in range(3, n+1, 3):
                assert 5*buckets[t, True] == 2*buckets[t, False]
        # At a first binary mismatch, the threshold digit fixes the result.
        y = (0, 1, 0)[(n-1) % 3]
        assert y == int((2**n * TARGET) // 1) % 2
    return output


def repair_checks():
    odds, total = word_counts()
    rows = {}
    for cap in (1, 2, 3, 6, 9):
        fail = Fraction(1, 2 ** cap)
        p_success = 1 - total * fail
        conditioned = TARGET * (1 - odds[1] * fail) / p_success
        assert conditioned - TARGET == -8 * fail / (63 * p_success)
        for initial in (0, 1):
            stops = [0] * (cap+1)
            for bits in product(range(2), repeat=cap):
                parity = initial
                for t, bit in enumerate(bits, 1):
                    parity ^= bit
                    if parity == 0:
                        stops[t] += 1
                        break
            assert stops[1:] == [2 ** (cap - t) for t in range(1, cap+1)]
            assert sum(stops) == 2**cap - 1
        rows[str(cap)] = {"unbalanced_success_conditioned_hot": str(conditioned),
                          "balanced_repair_abort_given_each_original_label": str(fail)}
    return {"odd_given_false": str(odds[0]), "odd_given_true": str(odds[1]),
            "odd_overall": str(total), "bounded_checks": rows,
            "mean_births_only_repair_odd_no_cap": str(Fraction(24, 7) + total * 2),
            "mean_births_time_balanced_repair_no_cap": str(Fraction(24, 7) + 2),
            "joint_abort_4_batches_3_repair_bits": str(1 - (1-Fraction(1, 8**4))*(1-Fraction(1, 8)))}


def calculate():
    f = TARGET
    # Controlled swap on prepaid work excitation yields identical classical F,B.
    joint = [[1-f, Fraction(0)], [Fraction(0), f]]
    probs = [1-f, f]
    distance = sum(abs(joint[i][j] - probs[i]*probs[j])
                   for i in range(2) for j in range(2)) / 2
    assert distance == Fraction(20, 49)
    return {"schema": 1, "source_files": {
            name: hashlib.sha256((PORTS / name).read_bytes()).hexdigest()
            for name in ("quantum_consensus_dispatch.py", "quantum_recursive_ports.py")},
            "target_hot": str(f), "true_three_bit_words": ["001", "010"],
            "retry_word": "111", "gate": gate_check(),
            "optimal_expected_bits": "2", "optimal_expected_bits_clock_independent": "24/7",
            "mean_three_bit_batches": "8/7", "finite_budgets": stopping_tables(),
            "restore_original_ancestor": repair_checks(),
            "thermal_target_flag_TV_to_product": str(distance),
            "prepaid_work_mean_expenditure_in_gaps": str(f)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = calculate()
    if args.check:
        if values != json.loads(RESULT.read_text(encoding="utf-8")):
            raise SystemExit("Stored independent results differ.")
    else:
        RESULT.write_text(json.dumps(values, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    digest = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()[:12]
    print(f"Round 1824 independent results verified: {digest}")
