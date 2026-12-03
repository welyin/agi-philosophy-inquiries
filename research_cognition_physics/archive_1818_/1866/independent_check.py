"""Conserved-sector work readout with a sealed outgoing thermal bit."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def choose(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def scalar_bounds(n, p):
    bath, paid, dumping = [], [], []
    total_variation = []
    for k in range(n + 1):
        d = choose(n, k)
        thermal = d * p**k * (1-p)**(n-k)
        marked = thermal * k / (n*p)
        accepting = min(1, choose(n,k-1)/d)
        bath.append(thermal * accepting)
        paid.append(marked * accepting)
        dumping.append(thermal * min(1,choose(n,k+1)/d))
        total_variation.append(abs(marked-thermal)/2)
    baseline = math.fsum(bath)
    blind = math.fsum(paid)
    unload = math.fsum(dumping)
    assert abs(baseline - unload*p/(1-p)) < 1e-12
    assert 0 <= blind-baseline <= math.fsum(total_variation) + 1e-12
    return {"empty_bit_thermal_baseline":baseline,"full_deposit_without_new_blank":unload,
            "blind_paid":blind,"blind_excess_over_thermal":blind-baseline,
            "fully_coherent_or_accessible_known_address":1.,
            "half_coherent_paid":(1+blind)/2,
            "blind_vs_thermal_trace_distance":math.fsum(total_variation),
            "one_site_paid_population":p+(1-p)/n,
            "adjacent_exchange_signal_half_coherent":(1-p)/n}


def annihilators(n,k):
    high = [word for word in range(2**n) if word.bit_count()==k]
    low = {word:i for i,word in enumerate(word for word in range(2**n) if word.bit_count()==k-1)}
    matrices = []
    for j in range(n):
        bit = 1 << j
        matrix = np.zeros((len(low),len(high)))
        for col,word in enumerate(high):
            if word & bit:
                sign = (-1)**((word & (bit-1)).bit_count())
                matrix[low[word^bit],col] = sign
        matrices.append(matrix)
    return matrices


def verify_spectrum(n,p):
    sums = np.zeros(3)
    measured = 0.
    for k in range(n+1):
        ops = annihilators(n,k)
        mode = sum(ops)/math.sqrt(n)
        proj = mode.T @ mode
        d = choose(n,k)
        rank = choose(n-1,k-1)
        assert np.allclose(proj @ proj,proj) and np.isclose(np.trace(proj),rank)
        assert np.allclose(np.diag(proj),k/n)
        per_word = p**k*(1-p)**(n-k)/p
        coherent = per_word*proj
        blind = np.diag(np.diag(coherent))
        output_rank = choose(n,k-1)
        for j,eta in enumerate((0.,.5,1.)):
            block = eta*coherent+(1-eta)*blind
            values = np.linalg.eigvalsh(block)[::-1]
            sums[j] += values[:output_rank].sum()
            if eta == .5:
                hop = ops[0].T @ ops[1] + ops[1].T @ ops[0]
                measured += np.trace(block @ hop)
    expected = scalar_bounds(n,p)
    assert np.allclose(sums,[expected["blind_paid"],expected["half_coherent_paid"],1.])
    assert np.isclose(measured,expected["adjacent_exchange_signal_half_coherent"])
    return {"n":n,"sorted_physical_blocks":sums.tolist(),"measured_exchange_at_eta_half":measured}


def calculation():
    thermal = read("../1865/results.json")
    previous = read("../1859/results.json")
    units = read("../1859/inputs.json")["new_static_fixture"]["geometry_length_per_KG_energy"]
    p = thermal["retuned"]["populations_before_after"][1]
    inner, outer = thermal["retuned"]["proper_gaps_a_b_KG"]
    salt = previous["source"]["P_paid_X_per_original_parent_trial"]
    table = {str(n):scalar_bounds(n,p) for n in (2,4,8,16,64,128)}
    row = table["8"]
    return {"p":p,"inner_outer_test_gaps_KG":[inner,outer],
            "payment_outer_full_self_gravity_KG":previous["active_branch"]["outer_proper_mass_gain"]/units,
            "additional_outer_gap_to_match_one_test_cell_KG":outer-previous["active_branch"]["outer_proper_mass_gain"]/units,
            "paid_population_gain_over_old_thermal_inventory_quanta":1-p,
            "known_minus_blind_outer_energy_per_original_trial_if_independent_ideal_routing_KG":salt*outer*(1-row["blind_paid"]),
            "blind_minus_unpaid_outer_energy_per_original_trial_if_independent_ideal_routing_KG":salt*outer*row["blind_excess_over_thermal"],
            "number_of_material_cells":table,"matrix_checks":[verify_spectrum(n,p) for n in (2,4,8)],
            "N8_thermal_baseline_detailed_balance_ratio":p/(1-p)}


def clean(val):
    if isinstance(val,dict):
        return {k:clean(v) for k,v in val.items()}
    if isinstance(val,list):
        return [clean(v) for v in val]
    if isinstance(val,(float,np.floating)):
        return float(f"{val:.11g}")
    return val


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args = p.parse_args()
    obj = clean(calculation())
    raw = (json.dumps(obj,indent=2,ensure_ascii=False)+"\n").encode()
    path = ROOT/"independent_results.json"
    if args.check:
        if read("independent_results.json") != obj:
            raise SystemExit("stored result differs")
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
