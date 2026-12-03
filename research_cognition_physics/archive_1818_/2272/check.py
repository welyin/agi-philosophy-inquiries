"""Count actual recursive birth shapes and distinguish a common and a local balance."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import runpy
import sys

import numpy as np


HERE = Path(__file__).resolve().parent


@lru_cache(None)
def trees(events):
    if events == 0:
        return (None,)
    return tuple((left, right)
                 for lsize in range(events)
                 for left in trees(lsize)
                 for right in trees(events - 1 - lsize))


def walk(tree, sign=1):
    if tree is None:
        return [], [sign]
    left_events, left_leaves = walk(tree[0], sign)
    right_events, right_leaves = walk(tree[1], -sign)
    return [sign] + left_events + right_events, left_leaves + right_leaves


def locally_paired(tree):
    if tree is None:
        return True
    left, right = tree
    return right is not None and all(locally_paired(t) for t in (left, *right))


def show(tree):
    return "." if tree is None else "(" + show(tree[0]) + show(tree[1]) + ")"


def narayana(n, positive):
    if positive < 1 or positive > n:
        return 0
    return comb(n, positive) * comb(n, positive - 1) // n


def seed_matrix(tree, birth):
    if tree is None:
        return np.eye(2)
    return np.kron(*(seed_matrix(child, birth) for child in tree)) @ birth


def run():
    inputs = json.loads((HERE / "inputs.json").read_bytes())
    path = HERE.parents[2] / inputs["seed_module"]
    sys.path.insert(0, str(path.parent))
    try:
        birth = runpy.run_path(str(path))["ENCODE"]
    finally:
        sys.path.pop(0)
    ket = {s: np.array([1, 1j*s])/np.sqrt(2) for s in (-1, 1)}
    rows = []
    example = None
    for n in range(1, inputs["max_enumerated_splits"] + 1):
        counts = Counter()
        local_count = 0
        for tree in trees(n):
            events, leaves = walk(tree)
            positive = events.count(1)
            counts[positive] += 1
            payments = (events.count(-1), positive)
            assert sum(leaves) == 1 + payments[0] - payments[1]
            assert (leaves.count(1), leaves.count(-1)) == (1 + payments[0], payments[1])
            paired = locally_paired(tree)
            local_count += paired
            if paired:
                assert payments[0] == payments[1]
            elif payments[0] == payments[1] and example is None:
                example = {"tree": show(tree), "event_signs_preorder": events, "leaf_signs": leaves}
            if n <= inputs["max_matrix_splits"]:
                encoded = seed_matrix(tree, birth)
                for root in (-1, 1):
                    product = np.array([1])
                    for leaf in leaves:
                        product = np.kron(product, ket[root * leaf])
                    np.testing.assert_allclose(encoded @ ket[root], product, atol=2.e-14)
        assert all(counts[p] == narayana(n, p) for p in range(n + 1))
        expected_local = 0 if n % 2 else comb(3*(n//2), n//2) // (n+1)
        assert local_count == expected_local
        rows.append({"splits": n, "all_shapes": sum(counts.values()),
                     "common_stock_balanced": 0 if n%2 else counts[n//2],
                     "local_ternary_shapes": local_count})
    large = {}
    for n in inputs["large_split_counts"]:
        fraction = narayana(n, n//2) / (comb(2*n, n)//(n+1))
        large[n] = round(fraction, 10)
    return {"ordered_tree_enumeration": rows, "first_balanced_nonlocal_shape": example,
            "balanced_fraction_if_counted_equally": large}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    output = (json.dumps(run(), ensure_ascii=False, indent=2) + "\n").encode()
    dest = HERE / "results.json"
    if parser.parse_args().check:
        if output != dest.read_bytes():
            raise SystemExit("2272 tree enumeration changed")
    else:
        dest.write_bytes(output)
    print("2272", sha256(output).hexdigest()[:12])
