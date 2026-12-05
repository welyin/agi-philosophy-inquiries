"""Known-address time records, measured on constant-payment quantum codes."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import itertools
import json
from math import comb
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def histories(n, k):
    return [s for s in itertools.product((0, 1), repeat=n) if sum(s) == k]


def conjugate(s):
    return tuple(1 - b for b in s)


def grouping(words, mode):
    groups = {}
    for s in words:
        if mode == "complement":
            key = min(s, conjugate(s))
        else:
            key = min(s[j:] + s[:j] for j in range(len(s)))
        groups.setdefault(key, []).append(s)
    return list(groups.values())


def check_flagged_code(n, k, mode):
    words = histories(n, k)
    group = grouping(words, mode)
    word_index = {s:i for i,s in enumerate(words)}
    d = len(group)
    v = np.zeros((len(words),d))
    for j, copies in enumerate(group):
        v[[word_index[s] for s in copies],j] = 1 / np.sqrt(len(copies))
    eye = np.eye(d)
    assert np.allclose(v.T @ v,eye)
    bits = np.array(words)
    for position in range(n):
        for bit in (0,1):
            compressed = v[bits[:,position] == bit,:]
            prob = k/n if bit else 1-k/n
            inverse_on_range = compressed.T / np.sqrt(prob)
            assert np.allclose(inverse_on_range @ compressed,np.sqrt(prob)*eye)
    row = {"n":n,"early":k,"histories":len(words),"code_dimension":d,
           "rank_upper":min(comb(n-1,k-1),comb(n-1,k)),"words_per_basis_vector":sorted(set(map(len,group)))}
    if mode == "complement":
        assert row["rank_upper"] == d
        first_masks = []
        for size in range(1,n+1):
            fidelity = None
            for selected in itertools.combinations(range(n), size):
                sectors = Counter()
                for pair in group:
                    b = tuple(pair[0][i] for i in selected)
                    sectors[min(b,conjugate(b))] += 1
                computed = sum(Fraction(t,d)**2 for t in sectors.values())
                if fidelity is None:
                    fidelity = computed
                assert fidelity == computed
            first_masks.append(str(fidelity))
        row["optimum_entanglement_fidelity_for_r_known_public_parts_r_1_through_n"] = first_masks
    return row


def compute():
    config = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    receipt = json.loads((ROOT/"../1859/results.json").read_text(encoding="utf-8"))["source"]
    examples = {e["n"]:e for e in config["examples"]}
    half = {str(n):check_flagged_code(n,n//2,"complement") for n in sorted(examples)}
    paid_eight = Fraction(*examples[8]["p"])
    k = 8 * paid_eight
    assert k.denominator == 1
    actual = check_flagged_code(8,int(k),"cyclic")
    actual["original_paid_schedule_p"] = str(paid_eight)
    actual["mean_original_parent_trials_if_iid_until_eight_payments"] = 8/receipt["P_paid_X_per_original_parent_trial"]
    assert half["8"]["optimum_entanglement_fidelity_for_r_known_public_parts_r_1_through_n"][1] == "25/49"
    return {"half_early_comparison":half,"registered_eight_payment_case":actual}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    obj = compute()
    data = (json.dumps(obj,ensure_ascii=False,indent=2)+"\n").encode("utf-8")
    path = ROOT/"independent_results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != obj:
            raise SystemExit("recorded result differs")
    else:
        path.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
