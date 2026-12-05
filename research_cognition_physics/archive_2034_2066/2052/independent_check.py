"""Occupation-routed deadlines on the actual four-leaf, two-positive code."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
WORDS = [tuple(map(int, w)) for w in itertools.product((0, 1), repeat=4) if sum(w) == 2]
ANCHORS = [(1, 1, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1)]
CODE = np.zeros((6, 3))
for k, w in enumerate(ANCHORS):
    CODE[WORDS.index(w), k] = 1 / math.sqrt(2)
    CODE[WORDS.index(tuple(1-v for v in w)), k] = -1 / math.sqrt(2)


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=4e-13)


def edge():
    move = runpy.run_path(str(HERE.parent / "../archive_2001_2033/2010" / "check.py"))["move"]
    touch = runpy.run_path(str(HERE.parent / "../archive_2001_2033/2008" / "check.py"))["next_state"]
    seed = (-1, 1, -1, 1)
    for bits in WORDS:
        low = tuple(2*v-1 for v in bits)
        state = (low, seed, -1, 3)
        end, _ = move(state, range(4), touch, 4)
        assert end == (seed, low, -1, 3)


def probabilities(perm, sign_blind_comparison=False):
    # Stinespring amplitude-squared of the one neutral address register.
    # Rows = true words, columns = actual sealed addresses.
    p = np.zeros((6, 4))
    for idx, w in enumerate(WORDS):
        for i in range(4):
            if sign_blind_comparison:
                p[idx, i] = (1/3 if w[i] else 2/3)/2
            elif w[i]:
                p[idx, perm[i]] = 1/2
    close(p.sum(axis=1), np.ones(6))
    return p


def instrument(p):
    joint = np.zeros((4, 2, 3))
    late_f = 0.
    lost_f = 0.
    for j in range(4):
        before_loss = np.diag(np.sqrt(p[:, j])) @ CODE
        close(before_loss.T @ before_loss, np.eye(3)/4)
        late_decoder = 2 * before_loss.T
        corrected = late_decoder @ before_loss
        close(corrected, np.eye(3)/2)
        late_f += np.trace(corrected)**2/9
        # Opposite values of the lost charge have orthogonal supports on
        # the remaining three rails because the initial total charge was fixed.
        for s in range(2):
            omit = np.zeros((8, 6))
            for idx, w in enumerate(WORDS):
                if w[j] == s:
                    kept = w[:j] + w[j+1:]
                    assert sum(2*k-1 for k in kept) == 1-2*s
                    row = sum(k*2**(2-i) for i,k in enumerate(kept))
                    omit[row, idx] = 1
            k = omit @ before_loss
            eff = k.T @ k
            joint[j, s] = np.diag(eff)
            close(eff, np.diag(joint[j, s]))
            norms = np.sqrt(joint[j, s])
            active = norms > 0
            basis = np.zeros_like(k)
            basis[:, active] = k[:, active]/norms[active]
            close(basis.T @ k, np.diag(norms))
            lost_f += np.trace(basis.T @ k)**2/9
    close(joint.sum(axis=(0, 1)), np.ones(3))
    return joint, float(lost_f), float(late_f)


def calculate():
    edge()
    rows = {}
    for perm in itertools.permutations(range(4)):
        fixed = sum(i == j for i,j in enumerate(perm))
        joint, f, f_late = instrument(probabilities(perm))
        close(f, (5+fixed)/9)
        close(f_late, 1)
        plus = joint[:, 1].mean(axis=1).sum()
        close(plus, (2+fixed)/6)
        rows[fixed] = rows.get(fixed, 0)+1
    pi = (1, 0, 3, 2)
    biased, f, f_late = instrument(probabilities(pi))
    fair, f_ref, _ = instrument(probabilities(pi, True))
    close(biased.mean(axis=2), fair.mean(axis=2))
    close(biased.sum(axis=1), np.ones((4, 3))/4)
    close(fair.sum(axis=1), np.ones((4, 3))/4)
    close(biased[0, 1], [1/4, 0, 0])
    close(fair[0, 1], [1/12]*3)
    close([f, f_late, f_ref], [5/9, 1, 1])
    return {"routing_by_fixed_points":
                [{"fixed": k, "number_of_bijections": rows[k],
                  "erased_optimal_partner_fidelity": f"{5+k}/9",
                  "delayed_optimal_partner_fidelity": 1}
                 for k in sorted(rows)],
            "per_address_for_every_input": "1/4",
            "pi_12_34_vs_local_blind_sign": {
                "mixed_source_per_address_lost_minus_and_plus": ["1/6", "1/12"],
                "j1_and_positive_for_three_true_inputs_miswired": ["1/4", "0", "0"],
                "j1_and_positive_for_three_true_inputs_comparison": ["1/12"]*3,
                "optimal_partner_fidelity_erased": ["5/9", "1"],
                "optimal_partner_fidelity_delayed": ["1", "1"]}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    data = json.dumps(result, indent=2) + "\n"
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_bytes(data.encode())
    print(hashlib.sha256(data.encode()).hexdigest()[:12])
