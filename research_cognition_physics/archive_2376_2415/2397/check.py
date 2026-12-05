"""守能置换与粗筛选供应40份带编码伙伴的热料。默认首次写入，--check 复验。"""
import argparse
from fractions import Fraction as F
import hashlib
import json
from math import comb, prod, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def old(key):
    return json.loads((HERE / CFG[key]).read_bytes())


def report(f):
    return {"fraction": str(f), "decimal": round(float(f), 12)}


def mixed_digits(index, radices):
    digits = []
    for radix in reversed(radices):
        index, remainder = divmod(index, radix)
        digits.append(remainder)
    assert index == 0
    return list(reversed(digits))


def rank_digits(digits, radices):
    index = 0
    for d, r in zip(digits, radices):
        assert 0 <= d < r
        index = r * index + d
    return index


def local_comparison(radix, filled, bit):
    """Physical inverse of the full SWAP, then X on the named word bit, as registered."""
    size = 1 << (radix - 1).bit_length()
    initial = np.zeros((size, 2, 2))
    initial[:radix, 0, 1] = 1 / sqrt(radix)
    def controlled_swap(wave):
        result = wave.copy()
        result[:filled] = wave[:filled].transpose(0, 2, 1)
        return result
    prepared = controlled_swap(initial)
    rho_mat = np.einsum("dar,dbr->ab", prepared, prepared)
    assert np.allclose(rho_mat, np.diag([1 - filled / radix, filled / radix]))
    assert np.allclose(prepared[:, 0, 0], 0) and np.allclose(prepared[:, 1, 1], 0)
    pure_signal = controlled_swap(prepared)
    assert np.allclose(pure_signal, initial)
    xor_order = np.arange(size) ^ (1 << bit)
    visibilities = []
    for dephase_material in (False, True):
        visibility = 0.0
        for branch in ((0, 1),) if not dephase_material else ((0,), (1,)):
            wave = np.zeros_like(prepared)
            wave[:, list(branch)] = prepared[:, list(branch)]
            restored = controlled_swap(wave)
            visibility += np.sum(restored * restored[xor_order])
        visibilities.append(F(float(visibility)).limit_denominator(100))
    return [report((1 - v) / 2) for v in visibilities]


def run():
    thermal = old("full_thermal_contract")
    n_hot, n_cold = thermal["hot_slots"], thermal["cold_slots"]
    radices = [5] * n_hot + [4] * n_cold
    denominator = prod(radices)
    fair = (denominator - 1).bit_length()
    assert str(denominator) == thermal["materials_only"]["denominator"] and fair == 84
    # Concrete reversible mixed-radix map: test all digit positions/carry boundaries.
    probes = {0, denominator - 1, denominator // 2}
    step = 1
    for radix in reversed(radices):
        for d in range(1, radix):
            probes.update((d * step - 1, d * step))
        step *= radix
    for j in probes:
        assert rank_digits(mixed_digits(j, radices), radices) == j
    assert list(range(300)) == [rank_digits(mixed_digits(j, [3, 5, 5, 4]), [3, 5, 5, 4]) for j in range(300)]
    source = old("birth_extraction")
    counts = source["native_parent_j_residues_at_four_births"]
    assert counts == [2, 4, 6, 4] and all(n % 2 == 0 for n in counts)
    weights = [1, 0, 0, 0]
    for _ in range(fair):
        weights = [sum(weights[(r - j) % 4] * (v // 2) for j, v in enumerate(counts)) for r in range(4)]
    odd = F(weights[1] + weights[3], sum(weights))
    repaired = 1 - odd / 2 ** CFG["repair_cap"]
    assert repaired == F(source["four_birth_protected_archives"]["previous_heat_history_only"]["ghz_and_parent_return_by_8_extra_births"])
    acceptance = F(denominator, 2**fair)
    fully_ready = repaired * acceptance
    stock = old("old_stock")["known_stock"]
    slots, charge = stock["N"], stock["K"]
    used = len(radices)
    fixed_ones = charge - used - 1
    fixed_zeros = slots - 2 * used - 2 - fixed_ones
    assert (fixed_ones, fixed_zeros) == (22, 24)
    for k in range(used + 1):
        assert k + (used - k) + fixed_ones + 1 == charge
    old_charge_chance = F(CFG["raw_charge_chance"])
    cap = CFG["raw_charge_trials"]
    fill_failure = sum(comb(cap, k) * old_charge_chance**k * (1 - old_charge_chance)**(cap - k) for k in range(charge))
    old_page_pass = (1 - F(1, 2**CFG["normal_block_bits"])**CFG["normal_tries"]) * (1 - F(1, 2**CFG["old_symmetric_repair_cap"]))
    assert abs(float(fill_failure) - stock["raw_stock_failure_at_cap"]) < 1e-14
    assert abs(float(old_page_pass) - stock["seed_accept_given_stock"]) < 1e-12
    all_launch = (1 - fill_failure) * old_page_pass * fully_ready
    receipts = old("first_thermal_run")["successor"]
    paid = {n: round(float(all_launch * F(v["new_payee_energy_per_launch"]["exact"])), 12) for n, v in receipts.items()}
    dark = {"hot_pure_dephased": local_comparison(5, 2, 1), "cold_pure_dephased": local_comparison(4, 1, 0)}
    assert [v["fraction"] for v in dark["hot_pure_dephased"]] == ["1/10", "1/2"]
    assert [v["fraction"] for v in dark["cold_pure_dephased"]] == ["0", "1/4"]
    return {
        "round": 2397, "radix_product": str(denominator), "coherent_fair_qubits": fair,
        "births_for_fair_qubits": CFG["births_per_fair_qubit"] * fair,
        "max_new_births_including_joint_repair": CFG["births_per_fair_qubit"] * fair + CFG["repair_cap"],
        "new_right_daughters_residual_three_bit_labels": 3 * fair,
        "extra_binary_digit_blanks_beyond_fair_registers": sum((r - 1).bit_length() for r in radices) - fair,
        "odd_joint_frame": report(odd), "parent_restored": report(repaired), "integer_test_pass": report(acceptance),
        "inventory_already_ready_new_supply_joint_pass": report(fully_ready),
        "includes_old_1200_trial_fill_and_old_page_preparation": round(float(all_launch), 12),
        "failed_integer_test_keeps_all_old_charge": True,
        "named_basis_energy_max_for_40_material_slots": used, "mean_material_excitation": report(F(2, 5)*n_hot + F(1, 4)*n_cold),
        "other_slots": {"complement_partners": used, "fixed_filled": fixed_ones, "fixed_empty": fixed_zeros, "work_pair_filled_empty": 2},
        "joint_dark_after_inverse_swap": dark, "old_paid_receipt_if_independent_controls_added_all_launch": paid,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = (json.dumps(run(), ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode()
    output = HERE / "results.json"
    if args.check:
        if output.read_bytes() != data:
            raise SystemExit("2397 frozen result mismatch")
    else:
        with output.open("xb") as f:
            f.write(data)
    print("2397", hashlib.sha256(data).hexdigest()[:12])
