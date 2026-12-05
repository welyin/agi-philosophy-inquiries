"""Finite reconstruction of a filtered relation from exchange-addressable spin pairs."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


def choose(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def parity_sector_sizes(n):
    if n % 2:
        return [0, 0]
    h = (n - 2) // 2
    return [choose(n-2, h)-choose(n-2, h-1),
            choose(n-2, h-1)-choose(n-2, h-2)]


def noncrossing_pairs(sites):
    if not sites:
        yield ()
    for split in range(1, len(sites), 2):
        for left in noncrossing_pairs(sites[1:split]):
            for right in noncrossing_pairs(sites[split+1:]):
                yield ((sites[0], sites[split]),) + left + right


def pair_columns(n):
    columns = []
    for pairs in noncrossing_pairs(tuple(range(n))):
        column = []
        for word in range(2**n):
            bits = [(word >> i) & 1 for i in range(n)]
            if any(bits[i] == bits[j] for i, j in pairs):
                column.append(0)
            else:
                column.append((-1)**sum(bits[i] for i, j in pairs))
        columns.append(column)
    return np.array(columns, dtype=np.int64).T


def wire_map(order):
    return np.array([sum(((word >> i) & 1) << dest for i, dest in enumerate(order))
                     for word in range(2**len(order))])


def add_independent(rows, vector, prime):
    work = vector.flatten().copy() % prime
    for col in sorted(rows):
        work = (work - work[col] * rows[col]) % prime
    nz = np.flatnonzero(work)
    if not len(nz):
        return False
    col = int(nz[0])
    rows[col] = work * pow(int(work[col]), -1, prime) % prime
    return True


def inverse_mod(matrix, p):
    d = len(matrix)
    work = np.column_stack((matrix, np.eye(d, dtype=np.int64))) % p
    for col in range(d):
        row = next(r for r in range(col, d) if work[r, col])
        work[[row, col]] = work[[col, row]]
        work[col] = (work[col] * pow(int(work[col,col]), -1, p)) % p
        for r in range(d):
            if r != col:
                work[r] = (work[r] - work[r,col] * work[col]) % p
    return work[:, d:]


def exchange_lie_rank(columns, n, p, exchange_sites):
    rows, pivots = {}, []
    for rowno, row in enumerate(columns):
        if add_independent(rows, row, p):
            pivots.append(rowno)
    d = len(pivots)
    assert d == columns.shape[1]
    inverse = inverse_mod(columns[pivots], p)
    swaps = []
    for site in exchange_sites:
        order = list(range(n))
        order[site:site+2] = reversed(order[site:site+2])
        permuted = columns[wire_map(order)]
        coord = inverse @ permuted[pivots] % p
        assert not np.any((columns @ coord - permuted) % p)
        swaps.append(coord)
    spaces = [{}, {}]
    queue = []
    for swap in swaps:
        if add_independent(spaces[1], swap, p):
            queue.append((1, swap))
    for parity, basis in queue:
        for swap in swaps:
            bracket = (basis @ swap - swap @ basis) % p
            newparity = 1-parity
            if add_independent(spaces[newparity], bracket, p):
                queue.append((newparity, bracket))
    return [len(rows) for rows in spaces]


def character_projector(n, columns):
    # Trace on magnetization zero minus trace on magnetization one.
    words = np.arange(2**n)
    weights = np.array([int(w).bit_count() for w in words])
    d = columns.shape[1]
    total = np.zeros((len(words), len(words)), dtype=np.int64)
    l1 = 0
    for order in itertools.permutations(range(n)):
        moved = wire_map(order)
        fixed = moved == words
        chi = int(np.count_nonzero(fixed & (weights == n//2))
                  - np.count_nonzero(fixed & (weights == n//2-1)))
        total[moved, words] += d * chi
        l1 += abs(d*chi)
    scale = math.factorial(n)
    assert np.array_equal(total @ total, scale * total)
    assert np.array_equal(total @ columns, scale * columns)
    assert np.array_equal(total, total.T) and np.trace(total) == d * scale
    return total, Fraction(l1, scale)


def run(spec):
    n = spec["physical_spins_per_site"]
    sizes = {str(k): parity_sector_sizes(k) for k in range(2, spec["heldout_carriers"]+1)}
    needed = spec["logical_unknown_dimension"]
    assert min(int(k) for k, v in sizes.items() if min(v)>=needed) == n
    columns = pair_columns(n)
    ranks = exchange_lie_rank(columns, n, spec["rank_prime"], range(n-1))
    fixed_ranks = exchange_lie_rank(columns, n, spec["rank_prime"], [0, 2, 3, 4])
    assert fixed_ranks == [4, 9]
    assert ranks == [10, 15]
    proj, l1 = character_projector(n, columns)
    scale = math.factorial(n)
    order = list(range(n))
    i, j = spec["distinguished_pair"]
    order[i], order[j] = order[j], order[i]
    swap = wire_map(order)
    partial_trace = int(np.trace(proj[swap, :]))//scale
    assert partial_trace == sizes[str(n)][1]-sizes[str(n)][0]
    d_s, d_t = sizes[str(n)]
    u = Fraction(spec["identity_arm_probability"])
    k_s, k_t = 2*u-1, Fraction(1)
    norm = d_s*k_s**2 + d_t*k_t**2
    ps, pt = k_s**2/norm, k_t**2/norm
    filter_success = norm/(d_s+d_t)
    rank_claim = d_s**2+d_t**2-1
    assert [ps, pt, filter_success] == [Fraction(1,14), Fraction(2,7), Fraction(7,10)]
    assert rank_claim == 12 and sizes["8"] == [5,9]
    # The selected pair stays fixed while unmarked addresses can be permuted.
    one_order, two_order = list(range(n)), list(range(n))
    one_order[2], one_order[3] = one_order[3], one_order[2]
    two_order[3], two_order[4] = two_order[4], two_order[3]
    one, two = wire_map(one_order), wire_map(two_order)
    loop = one[two[one[two]]]
    tr_all = Fraction(int(np.trace(proj[loop])), scale)
    tr_signed = Fraction(int(np.trace(proj[swap[loop]])), scale)
    tr_s, tr_t = (tr_all-tr_signed)/2, (tr_all+tr_signed)/2
    assert (tr_s, tr_t) == (-1, 0)
    overlap = ps * tr_s + pt * tr_t
    assert overlap == Fraction(-1, 14)
    # Direct partner check after a projective parity test on an unknown qubit.
    code = np.vstack((np.eye(2)/np.sqrt(3), np.eye(2)*np.sqrt(2/3), np.zeros((1,2))))
    for block, prob in [(code[:2], 1/3), (code[2:], 2/3)]:
        assert np.allclose(block.T@block, np.eye(2)*prob)
    p0 = Fraction(d_s+d_t, 2**n)
    return {"singlet_and_triplet_branch_sizes":sizes, "minimum_sites":n,
            "real_and_imaginary_modular_exchange_ranks":ranks,
            "physical_singlet_projector_rank":d_s+d_t,
            "projector_lcu_l1":str(l1), "ideal_spin_zero_rate":str(p0),
            "binary_filter_rate_given_spin_zero":str(filter_success),
            "end_to_end_ideal_rate":str(p0*filter_success),
            "end_to_end_controlled_permutation_rate":str(p0*filter_success/l1**2),
            "schmidt_weights_and_multiplicities":[[str(pt), d_t],[str(ps),d_s]],
            "effective_connected_group_dimension":rank_claim,
            "pointer_preserving_exchange_real_imaginary_ranks":fixed_ranks,
            "one_end_commutator_signed_overlap":str(overlap),
            "one_end_commutator_join_rate":str(overlap**2),
            "classical_parity_log_old_rejoin_probability":str((d_s*ps)**2+(d_t*pt)**2),
            "five_copy_support_check":str((d_s*ps**5+d_t*pt**5)**2),
            "six_copy_cyclic_join_heldout":str((d_s*ps**6+d_t*pt**6)**2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent
    data = run(json.loads((folder/"inputs.json").read_text(encoding="utf-8")))
    path = folder/"results.json"
    if args.check:
        assert data == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(data, sort_keys=True, indent=2)+"\n", encoding="utf-8")
    print("PASS", hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12])
