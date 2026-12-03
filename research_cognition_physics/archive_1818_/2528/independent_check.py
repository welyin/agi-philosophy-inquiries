"""Per-address optical shelving and a proposed charge-free readout on the Ca+ node."""
from fractions import Fraction
from hashlib import sha256
from itertools import product
from math import ceil, log, log1p, prod
from pathlib import Path
import argparse
import json

HERE = Path(__file__).resolve().parent
FILE = HERE / "independent_results.json"


def distributions(n, bright_return, branch):
    true_slots = [branch * bright_return**j for j in range(n)]
    independent = [Fraction(1)]
    for p in true_slots:
        nxt = [Fraction(0)] * (len(independent) + 1)
        for count, prob in enumerate(independent):
            nxt[count] += prob * (1 - p)
            nxt[count + 1] += prob * p
        independent = nxt
    # Independent forward propagation of all three physical populations.
    bright, wrong, shelved = Fraction(1), Fraction(0), Fraction(0)
    for _ in range(n):
        shelved += branch * bright
        wrong += (1 - bright_return - branch) * bright
        bright *= bright_return
    assert bright + wrong + shelved == 1 and shelved == sum(true_slots)
    assert sum(independent) == 1
    assert sum(j*p for j, p in enumerate(independent)) == shelved
    assert independent[0] == prod(1 - p for p in true_slots)
    return true_slots, shelved, independent


def conditional_row(n, b, r):
    slots, shelf, iid = distributions(n, r, b)
    gap = shelf - (1 - iid[0])
    pairs = sum(Fraction(k * (k - 1), 2) * m for k, m in enumerate(iid))
    assert pairs == sum(x * y for i, x in enumerate(slots) for y in slots[i + 1:])
    return {
        "first_and_last_true_single_probabilities": [float(slots[0]), float(slots[-1])],
        "same_mean_number_or_exclusive_final_D": float(shelf),
        "independent_final_or_under_faithful_latch": float(1 - iid[0]),
        "local_latch_gap": float(gap),
        "independent_ge_two_probability": float(1 - iid[0] - iid[1]),
        "independent_mean_same_ion_pairs": float(pairs),
        "uniform_95pct_Hoeffding_launches_each_hypothesis_known_centres": ceil(
            2 * log(40) / float(gap)**2
        )
    }


def results():
    b = Fraction(6, 100)
    r = (1 - b) * Fraction(2, 3)
    two, _, _ = distributions(2, r, b)
    p1, p2 = two
    coincidence = p1 * p2
    same = [1-p1-p2, p2, p1, Fraction(0)]
    alternate = [(p1 if x else 1-p1)*(p2 if y else 1-p2)
                 for x, y in product((0, 1), repeat=2)]
    assert sum(abs(x-y) for x, y in zip(same, alternate))/2 == 2*coincidence
    typical = {}
    for eta in (1, .1, .01):
        q = float(coincidence)*eta**2
        typical[str(eta)] = {"independent_probability_of_two_registered": q,
                             "launches_to_see_one_with_95pct_if_iid": ceil(log(.05)/log1p(-q))}
    rows = {str(n):conditional_row(n, b, r) for n in (2, 4, 11)}
    assert round(100*float(b/(1-r)), 1) == 16.1
    assert 0.00950 < rows["11"]["local_latch_gap"] < 0.00951
    return {
        "round": 2528,
        "source": "Cui et al., Nat. Commun. 17, 697 (2026), doi:10.1038/s41467-025-67311-5; arXiv:2503.13898 Appendix B",
        "article_12km": {"active_ions":4, "excitation_bins_per_ion":11, "time_bins":44,
                        "burst_us":87, "target_input_nm":866, "converted_nm":1558,
                        "heralded_Hz":4.28},
        "test_is_a_changed_program": True,
        "ideal_per_excitation": {"shelf_branch":float(b), "return_to_bright":float(r),
                                "wrong_ground_branch":float(1-r-b),
                                "infinite_no_pump_D":float(b/(1-r))},
        "new_no_pump_gate_test": rows,
        "two_gate_total_variation":float(2*coincidence),
        "two_gate_tagged_coincidence_illustrations":typical,
        "local_qubit_only_two_Bell_overlap_upper":0.5,
        "four_reserved_qubits_only_five_Bell_overlap_upper":0.5
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    check = ap.parse_args().check
    body = json.dumps(results(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if check:
        if FILE.read_text(encoding="utf-8") != body:
            raise SystemExit("2528 independent saved result mismatch")
    else:
        FILE.write_text(body, encoding="utf-8")
    print("2528 independent " + sha256(body.encode()).hexdigest()[:12])

