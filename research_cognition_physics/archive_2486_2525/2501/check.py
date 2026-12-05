"""Exact modular Lie-rank witnesses and direct spin-space circuit readout."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def multiplicity(n, twice_j):
    r = (n - twice_j) // 2
    if twice_j < 0 or twice_j > n or (n - twice_j) % 2:
        return 0
    return math.comb(n, r) - (math.comb(n, r - 1) if r else 0)


def branches(n, twice_j):
    """Standard two-row tableaux as row sequences of successive box additions."""
    result = []
    for word in itertools.product((0, 1), repeat=n):
        a = b = 0
        for row in word:
            a += int(row == 0)
            b += int(row == 1)
            if a < b:
                break
        else:
            if a - b == twice_j:
                result.append(word)
    return result


def exchange_rank(n, twice_j, prime):
    words = branches(n, twice_j)
    dim = len(words)
    identity = np.eye(dim, dtype=np.int64)
    adjacent = []
    for i in range(n - 1):
        s = np.zeros((dim, dim), dtype=np.int64)
        for col, word in enumerate(words):
            content = [word[:idx].count(row) - row for idx, row in enumerate(word)]
            r = content[i + 1] - content[i]
            inv = pow(r % prime, -1, prime)
            s[col, col] = inv
            swapped = word[:i] + (word[i+1], word[i]) + word[i+2:]
            if word[i] != word[i+1] and swapped in words:
                s[words.index(swapped), col] = (1 + inv) % prime
        adjacent.append(s)
    congruent = lambda a, b: np.array_equal(a % prime, b % prime)
    assert all(congruent(s @ s, identity) for s in adjacent)
    for i, s in enumerate(adjacent):
        for j in range(i + 1, len(adjacent)):
            t = adjacent[j]
            if j == i + 1:
                assert congruent(s @ t @ s, t @ s @ t)
            else:
                assert congruent(s @ t, t @ s)
    traceless = [(s - ((int(np.trace(s)) * pow(dim, -1, prime)) % prime) * identity) % prime
                 for s in adjacent]
    pivots, queue = {}, []

    def add(matrix):
        vector = matrix.flatten() % prime
        for pivot in sorted(pivots):
            if vector[pivot]:
                vector = (vector - vector[pivot] * pivots[pivot]) % prime
        if np.any(vector):
            pivot = int(np.flatnonzero(vector)[0])
            pivots[pivot] = vector * pow(int(vector[pivot]), -1, prime) % prime
            queue.append(matrix % prime)

    for s in traceless:
        add(s)
    for elt in queue:
        for s in traceless:
            add(elt @ s - s @ elt)
        if len(queue) == dim * dim - 1:
            break
    assert len(queue) == dim * dim - 1
    return {"n": n, "twice_j": twice_j, "multiplicity": dim,
            "traceless_rank_lower_bound_mod_p": len(queue), "upper_bound": dim**2 - 1}


def swap(vector, n, a, b):
    # one-based addresses; additional leading axes can carry test partners
    prefix = vector.size // 2**n
    array = vector.reshape((prefix,) + (2,)*n)
    return np.swapaxes(array, a, b).reshape(vector.shape)


def eig_project(vector, n, a, b, sign):
    return (vector + sign * swap(vector, n, a, b)) / 2


def kval(*vectors):
    value = np.array([1.0])
    for vector in vectors:
        value = np.kron(value, vector)
    return value


def real(value):
    return round(float(np.real(value)), 12)


def physical_check(config):
    z, o = np.array([1.,0]), np.array([0.,1])
    sing = (kval(z,o) - kval(o,z))/math.sqrt(2)
    trip = [kval(z,z), (kval(z,o) + kval(o,z))/math.sqrt(2), kval(o,o)]
    zero = np.zeros(64)

    def two_trip(single):
        value = zero.copy()
        for i, sign in enumerate((1,-1,1)):
            v = [trip[i], trip[2-i]]
            v.insert(single, sing)
            value += sign*kval(*v)/math.sqrt(3)
        return value

    ea, eb, ec = [two_trip(i) for i in range(3)]
    # Unique total singlet of three spin-one factors, signed permutations.
    t = zero.copy()
    for permutation in itertools.permutations(range(3)):
        inversions = sum(a>b for i,a in enumerate(permutation) for b in permutation[i+1:])
        t += (-1)**inversions*kval(*(trip[i] for i in permutation))/math.sqrt(6)
    old = np.stack([ea, eb, ec], axis=1)
    target = np.stack([ea, eb, t], axis=1)
    assert np.allclose(old.T @ old, np.eye(3))
    assert np.allclose(target.T @ target, np.eye(3))
    ec5, t5 = [np.sqrt(2)*v.reshape(32,2) for v in (ec,t)]
    assert np.allclose(ec5.T @ ec5,np.eye(2)) and np.allclose(t5.T @ t5,np.eye(2))
    assert np.allclose(ec5.T @ t5,0)
    u5 = np.eye(32) - ec5 @ ec5.T - t5 @ t5.T + t5 @ ec5.T - ec5 @ t5.T
    u = np.kron(u5,np.eye(2))
    assert np.allclose(u.T @ u,np.eye(64)) and np.allclose(u @ old,target)
    reference = np.stack([kval(ea,sing),kval(eb,sing),kval(t,sing)])/math.sqrt(3)
    assert np.isclose(np.linalg.norm(reference),1)
    rebuild = np.stack([kval(u @ old[:,i],sing) for i in range(3)])/math.sqrt(3)
    fidelity = abs(np.vdot(reference,rebuild))**2
    assert np.isclose(fidelity,1)
    x = kval(ea,sing)
    calc, energy = {}, {}
    for apply_c, apply_w in itertools.product((0,1),repeat=2):
        v = x.copy()
        for active, pair in zip((apply_c, apply_w), config["challenge_swaps"]):
            if active:
                v = swap(v,8,*pair)
        probs = []
        for t_c,t_w in itertools.product((0,1),repeat=2):
            w = eig_project(v,8,*config["challenge_pair_readouts"][0],1 if t_c else -1)
            w = eig_project(w,8,*config["challenge_pair_readouts"][1],1 if t_w else -1)
            probs.append(real(np.vdot(w,w)))
        assert np.isclose(sum(probs),1)
        calc[f"{apply_c}{apply_w}"]=probs
        triplet_probs = [real(np.linalg.norm(eig_project(v,8,*pair,1))**2)
                         for pair in [[1,2],[3,4],[5,6],[7,8]]]
        energy[f"{apply_c}{apply_w}"] = {
            "dimer_triplet_probabilities_in_address_order":triplet_probs,
            "bare_work_in_Delta_when_old_gap_Delta_and_last_gap_8Delta":
                real(sum(triplet_probs[:3]) - 2 + 8*triplet_probs[3])}
    assert np.allclose(calc["11"],[1/16,3/16,3/16,9/16])
    # A two-packet spectator's spin may rotate without giving the registered
    # change in either pair-spin scalar.
    uphase=np.array([[0,1],[-1,0]],dtype=float)
    v=x.reshape((2,)*8)
    for site in (1,2,3,4,5,7,8):
        v=np.moveaxis(np.tensordot(uphase,v,axes=(1,site-1)),0,site-1)
    v=v.flatten()
    p=np.linalg.norm(eig_project(eig_project(v,8,1,2,1),8,7,8,1))**2
    assert np.isclose(p,0)
    return {"target_embedding_partner_Bell_fidelity":real(fidelity),
            "probabilities_in_order_both_singlet_colour_only_singlet_weak_only_singlet_neither":calc,
            "bare_energy_for_calibrated_combined_gap_example":energy,
            "both_triplet_after_real_space_rotation_only":real(p)}

def centre_audit():
    omega=np.exp(2j*np.pi/3)
    records=[]
    for t,p in itertools.product(range(3),range(2)):
        c,w=omega**t,(-1)**p
        d=1-c-w+c*w
        rate=real(d.real/3)
        assert rate==int(t!=0 and p==1)
        records.append({"triality":t,"weak_parity":p,"D_Re":real(d.real),
                        "D_Im":real(d.imag),"joint_probability":rate})
    return records


def work_ladder():
    output={}
    for length in (1,2,4,8,16):
        state=np.sin(np.pi*np.arange(1,length+1)/(length+1))
        state/=np.linalg.norm(state)
        overlap=state[:-1] @ state[1:]
        chain=np.diag(np.ones(length-1)/2,1)+np.diag(np.ones(length-1)/2,-1)
        max_overlap=np.linalg.eigvalsh(chain)[-1]
        assert np.isclose(max_overlap,overlap) and np.isclose(overlap,np.cos(np.pi/(length+1)))
        output[str(length)]={"max_overlap":real(overlap),"partner_entanglement_fidelity":real((5+4*overlap)/9)}
    return output


def run(config):
    sectors={}
    for n in range(9):
        sectors[str(n)]={str(j):multiplicity(n,j) for j in range(n%2,n+1,2)}
    allowed={}
    for total in (2,4,6,8):
        allowed[str(total)]=[
            max(multiplicity(n,j) for j in range(n%2,n+1,2) if multiplicity(total-n,j))
            for n in range(total+1)]
    assert allowed["6"]==[1,1,1,2,3,5,5]
    physical=physical_check(config)
    errors=config["calibration_error_example"]
    return {"doubled_spins_and_multiplicities":sectors,
            "largest_multiplicity_by_delivered_piece_count_for_pure_source_singlet":allowed,
            "exchange_derived_algebras":[exchange_rank(n,j,config["prime"]) for n,j in [(5,1),(4,2),(3,1)]],
            "source_and_sibling":physical,
            "centre_audit":centre_audit(),"contiguous_work_support":work_ladder(),
            "branching_only_comparator_double_change_upper":0,
            "comparison_upper_with_calibrated_joint_contamination":real(sum(errors.values())),
            "native_conditional_double_change":9/16,"incremental_success_given_prepared_blocks":1}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    saved=HERE/"results.json"
    if args.check:
        assert out==json.loads(saved.read_text(encoding="utf-8"))
    else:
        saved.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest()[:12])
