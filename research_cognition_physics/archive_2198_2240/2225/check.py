"""Check real histories, finite-temperature eligibility, and audit-dependent capacity."""
import argparse
import itertools
import json
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "inputs.json").read_bytes())
B, R = DATA["work_top"], DATA["radiation_top"]
LEVEL = DATA["matter_levels"]
DW = (LEVEL["B_daughter"] - LEVEL["A_daughter"],
      LEVEL["B_parent"] - LEVEL["A_parent"])
DR = (LEVEL["A_parent"] - LEVEL["A_daughter"],
      LEVEL["B_parent"] - LEVEL["B_daughter"])


def gibbs(top, ratio):
    weights = [Fraction(*ratio)**i for i in range(top+1)]
    return [w/sum(weights) for w in weights]


WORK = gibbs(B, DATA["gibbs_ratio_work"])
RAD = gibbs(R, DATA["gibbs_ratio_radiation"])


def payments(k, w):
    return (k-w)*DW[0]+w*DW[1], (k-w)*DR[0]+w*DR[1]


def rate(k, w):
    debit, credit = payments(k, w)
    if credit > R:
        return Fraction()
    return sum(WORK[debit:])*sum(RAD[:R-credit+1])


def traverse(n, r, word):
    """Run both operations of each transaction in physical order; refuse at an end stop."""
    rows = []
    for s in word:
        a = LEVEL["A_parent"]
        initial_total = n+r+a
        if s == 0:
            if r+DR[s] > R:
                return None
            a, r = LEVEL["A_daughter"], r+DR[s]
            assert a+n+r == initial_total
            if n < DW[s]:
                return None
            a, n = LEVEL["B_daughter"], n-DW[s]
        else:
            if n < DW[s]:
                return None
            a, n = LEVEL["B_parent"], n-DW[s]
            assert a+n+r == initial_total
            if r+DR[s] > R:
                return None
            a, r = LEVEL["B_daughter"], r+DR[s]
        assert a+n+r == initial_total
        rows.append((n,r))
    return rows


def capacity(segments, dim):
    k = sum(segments)
    classes = Counter()
    for word in itertools.product((0,1), repeat=k):
        start = 0
        signature = []
        for length in segments:
            signature.append(sum(word[start:start+length]))
            start += length
        classes[tuple(signature)] += 1
    certified = [(rate(k, sum(sig)), sig) for sig, size in classes.items() if size >= dim]
    for sig, size in classes.items():
        assert math.prod(math.comb(length, w) for length,w in zip(segments,sig)) == size
    if not certified:
        return {"rate": 0.0, "one_optimal_signature": None}
    p, sig = max(certified)
    return {"rate": float(p), "one_optimal_signature": list(sig)}


def tree_word(tree, root=0):
    return (root,) if tree is None else tree_word(tree[0],root)+tree_word(tree[1],1-root)


def bell_test(word, checkpoints):
    other = tuple(1-i for i in word)
    assert sum(word)*2 == len(word)
    success = overlap = Fraction()
    for n, pn in enumerate(WORK):
        for r, pr in enumerate(RAD):
            left, right = traverse(n,r,word), traverse(n,r,other)
            assert (left is None) == (right is None)
            if left is None:
                continue
            success += pn*pr
            if all(left[j-1] == right[j-1] for j in checkpoints):
                overlap += pn*pr
    return {"delivered":float(success), "delivered_and_Bell":float((success+overlap)/2),
            "Bell_given_delivery":float((success+overlap)/(2*success))}


def run():
    for k in range(1,5):
        for word in itertools.product((0,1),repeat=k):
            total = Fraction()
            debit, credit = payments(k,sum(word))
            for n, pn in enumerate(WORK):
                for r, pr in enumerate(RAD):
                    rows = traverse(n,r,word)
                    assert (rows is not None) == (n >= debit and r+credit <= R)
                    if rows is not None:
                        assert rows[-1] == (n-debit,r+credit)
                        total += pn*pr
            assert total == rate(k,sum(word))
    sibling = (None,None)
    balanced = tree_word((sibling,sibling))
    comb = tree_word(((sibling,None),None))
    assert balanced == (0,1,1,0) and comb == (0,1,1,1)
    e = Fraction(*DATA["intermediate_binary_read_error"])
    root_overlap = math.sqrt(float(e*(1-e)))
    # Joint probability of a completed two-job delivery, the emitted bit and the
    # initial role. At the first deadline the receiver has only that bit.
    early = [[Fraction() for _ in range(2)] for _ in range(2)]
    late = Fraction()
    for n, pn in enumerate(WORK):
        for r, pr in enumerate(RAD):
            for role in (0,1):
                path = traverse(n,r,(role,1-role))
                if path is None:
                    continue
                mark = (path[0][0]//2) % 2
                n_from_final = path[1][0]+8
                label_zero_mark = ((n_from_final-3)//2) % 2
                for bit in (0,1):
                    prob = pn*pr*(1-e if mark == bit else e)/2
                    early[bit][role] += prob
                    if (bit ^ label_zero_mark) == role:
                        late += prob
    early_best = sum(max(row) for row in early)
    assert late == rate(2,1)*(1-e)
    return {"work_and_radiation": {"debit":DW,"credit":DR},
            "history_rate_by_weight": {str(k):[float(rate(k,w)) for w in range(k+1)] for k in (1,2,3,4)},
            "four_visits": {str(blocks):{str(dim):capacity(blocks,dim) for dim in (2,4,6,7)}
                            for blocks in DATA["audit_segments_four"]},
            "ancestor": {"two_final":bell_test((0,1),[2]),
                         "two_after_first":bell_test((0,1),[1,2]),
                         "four_after_siblings":bell_test(balanced,[2,4]),
                         "four_after_first":bell_test(balanced,[1,4]),
                         "four_wrong_order":bell_test((0,0,1,1),[2,4]),
                         "uneven_tree_logical_basis_weights":[sum(comb),len(comb)-sum(comb)],
                         "eight_balanced_max_readiness":float(rate(8,4))},
            "one_bit_midcourse": {"error":float(e),"conditional_Bell_coherent_marker":0.5+root_overlap,
                                   "early_joint_delivery_and_best_guess":float(early_best),
                                   "early_guess_given_delivery":float(early_best/rate(2,1)),
                                   "late_joint_delivery_and_best_guess":float(late),
                                   "full_denominator_coherent_marker":float(rate(2,1))*(0.5+root_overlap),
                                   "full_denominator_hidden_perfect_copy":float(rate(2,1))/2}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = json.loads(json.dumps(run()))
    if parser.parse_args().check:
        assert result == json.loads((HERE / "results.json").read_bytes())
        print("2225 checked all histories through four visits, audit ranks and heralded partner tests.")
    else:
        print(json.dumps(result, indent=2))
