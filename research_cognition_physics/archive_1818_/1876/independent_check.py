"""Quantum two-slot reference from the same sharply two-transitive paid routing menu."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / "independent_results.json"


def multiplication_table(n, polynomial):
    table = np.empty((n, n), dtype=int)
    for x in range(n):
        for y in range(n):
            a, b, word = x, y, 0
            while b:
                if b & 1:
                    word ^= a
                b >>= 1
                a <<= 1
                if a & n:
                    a ^= polynomial
            table[x, y] = word
    for row in table[1:]:
        assert len(set(row)) == n
    return table


def trace_bits(table):
    n = len(table)
    value = np.arange(n)
    bit = np.zeros(n, dtype=int)
    for _ in range(n.bit_length()-1):
        bit ^= value
        value = table[value, value]
    assert set(bit)=={0,1} and (value == np.arange(n)).all()
    return bit


def route_check(n, input_pair):
    table = multiplication_table(n, {8:11, 128:131}[n])
    field_trace = trace_bits(table)
    masks = np.array([[(-1)**((s & i).bit_count()) for i in range(n)] for s in range(n)])
    assert np.array_equal(masks.T @ masks, n*np.eye(n))
    original = np.arange(1,n)[field_trace[1:]==0]
    count = np.zeros((n,n),dtype=int)
    for scalar in range(1,n):
        inverse = int(np.where(table[scalar]==1)[0][0])
        for hole in range(n):
            a,b = (table[scalar,site]^hole for site in input_pair)
            count[a,b] += 1
            occupied = table[scalar,original]^hole
            assert hole not in occupied and not np.any(field_trace[table[inverse,occupied^hole]])
    assert np.array_equal(count, np.ones((n,n), dtype=int)-np.eye(n, dtype=int))
    return int(len(original))


def two_site_state(ket, n, u, v):
    # ket[occupation word, partner]. Erase exactly the same complement on both sides.
    complement = [i for i in range(2**n) if not i & ((1<<u)|(1<<v))]
    entries = np.stack([ket[np.array(complement) | (a<<u) | (b<<v)]
                        for a,b in itertools.product(range(2),repeat=2)], axis=1)
    amplitudes = entries.reshape(len(complement), -1)
    return amplitudes.T @ amplitudes.conj()


def unknown_partner_check():
    n, k = 8, 3
    rng = np.random.default_rng(1876)
    ket = np.zeros((2**n,2),dtype=complex)
    occupied = [w for w in range(2**n) if w.bit_count()==k]
    ket[occupied] = rng.standard_normal((len(occupied),2)) + 1j*rng.standard_normal((len(occupied),2))
    ket /= np.linalg.norm(ket)
    partner = ket.T @ ket.conj()
    rows = [two_site_state(ket,n,u,v) for u,v in itertools.permutations(range(n),2)]
    joint = sum(rows) / len(rows)
    block_probs = np.array([(n-k)*(n-k-1),k*(n-k),k*(n-k),k*(k-1)])/(n*(n-1))
    target = np.kron(np.diag(block_probs),partner)
    z = np.diag([1,-1])
    flipped = np.kron(np.kron(z,np.eye(2)),np.eye(2))
    np.testing.assert_allclose((joint + flipped @ joint @ flipped)/2, target, atol=1e-13)
    coherence = joint[2:4,4:6]
    trace_distance = abs(np.linalg.eigvalsh(joint-target)).sum()/2
    np.testing.assert_allclose(trace_distance, np.linalg.svd(coherence,compute_uv=False).sum(), atol=1e-13)
    return round(trace_distance,8)


def calculate():
    n = 128
    k = route_check(n,(31,75))
    assert k == 63 and route_check(8,(3,6)) == 3
    small = unknown_partner_check()
    p = k/n
    c = k*(n-k)/(n*(n-1))
    old = json.loads((HERE.parent/"1866/results.json").read_bytes())
    gap = old["gap_KG"]
    q = old["p"]
    old_pair = np.array([(1-q)**2,q*(1-q),q*(1-q),q*q])
    paid_pair = np.array([(n-k)*(n-k-1),k*(n-k),k*(n-k),k*(k-1)])/(n*(n-1))
    balanced_sectors_partner = 2*c/(n-k+1)
    return {
        "slots":n, "fixed_excitations":k, "occupation":p,
        "route_count": n*(n-1), "distinct_source_target_pairs_per_ordered_pair": n*(n-1),
        "maximum_Dicke_trace_distance_to_diagonal_pair":round(c,12),
        "diagonal_pair_trace_distance_to_iid_same_occupation":round(2*p*(1-p)/(n-1),12),
        "gap_KG":gap, "matching_beta_per_KG":round(math.log((1-p)/p)/gap,10),
        "paid_pair_distance_to_old_named_Gibbs_pair":round(abs(old_pair-paid_pair).sum()/2,12),
        "same_density_gibbs_error_with_1pct_conditional_sign_bias_and_0p001_gate_error":
            round(2*p*(1-p)/(n-1) + .01*c + 2*.001,12),
        "pair_locally_diagonal_but_flagged_distance":round(balanced_sectors_partner,12),
        "conditional_sign_program_minimum_bits_in_this_route_family":7,
        "fixed_route_signs_suffice_for_arbitrary_inputs":False,
        "sharp_total_program_entropy_in_signed_affine_menu_bits":round(math.log2(n*(n-1))+7,10),
        "maximally_mixed_complement_not_assumed":True, "small_unknown_partner_distance":small,
    }


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result=calculate()
    if args.check:
        assert result==json.loads(OUT.read_bytes()), "Independent two-port result differs"
        print("1876 independent",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
    else:
        OUT.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
