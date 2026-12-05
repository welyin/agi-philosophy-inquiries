"""Local-charge twirl and addressed decoding of a conjugation-even birth code."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def complement(word):
    return tuple(1 - bit for bit in word)


def weight_words(n, k):
    return [w for w in itertools.product((0, 1), repeat=n) if sum(w) == k]


def maximal_dimension(n, require_zero=False):
    candidates = []
    for k in range(n//2+1):
        if require_zero and 2*k != n:
            continue
        words = weight_words(n,k)
        if 2*k == n:
            words = [w for w in words if w < complement(w)]
        candidates.append(len(words))
    return max(candidates, default=0)


def birth_frame(count):
    # An E-even N produces the two values s. Retain the original named C leaf
    # to generate each N(-s_leaf), which in turn produces a new neutral pair.
    orientations = [1]
    for side in ([1,1,-1][:count-1]):
        orientations.append(-side)
    return tuple((s+1)//2 for s in orientations)


def index(word):
    return int("".join(str(bit) for bit in word), 2)


def decoder_test(n):
    base = birth_frame(n)
    k = sum(base)
    words = weight_words(n,k)
    if 2*k == n:
        words = [w for w in words if w[0] == base[0]]
    assert base in words
    d = len(words)
    assert d == 3
    # The joint orientation basis x represents the actual pair |x>_A|bar(x)>_B.
    encoding = np.zeros((2**n, d), complex)
    for j, word in enumerate(words):
        encoding[index(word), j] = 1/math.sqrt(2)
        encoding[index(complement(word)), j] = 1/math.sqrt(2)
    identity = np.eye(d)
    assert np.allclose(encoding.conj().T @ encoding, identity)
    assert np.allclose(encoding[::-1], encoding)
    fourier = np.exp(-2j*np.pi*np.arange(d)[:,None]*np.arange(d)/d)/math.sqrt(d)
    assert np.allclose(fourier @ fourier.conj().T, identity)
    conditionals = []
    for r in range(d):
        recovered_maps = []
        for branch in (0,1):
            gather = np.zeros((d,2**n), complex)
            for j, word in enumerate(words):
                x = word if branch == 0 else complement(word)
                bob = complement(x)
                assert sum(bob) == n - sum(x)
                gather[j,index(x)] = fourier[r,j] * np.exp(2j*np.pi*r*j/d)
            recovered_maps.append(gather @ encoding)
        expected = identity / math.sqrt(2*d)
        assert all(np.allclose(v, expected) for v in recovered_maps)
        # Each sector and public outcome separately act as a scalar on every
        # input matrix unit, sufficient even in the presence of a reference.
        for a,b in itertools.product(range(d), repeat=2):
            unit = np.outer(identity[a], identity[b])
            recovered = sum(v @ unit @ v.conj().T for v in recovered_maps)
            assert np.allclose(recovered, unit/d)
        conditionals.append(round(sum(abs(m[0,0])**2 for m in recovered_maps),12))
    local_charges = sorted({2*sum(w)-n for w in (*words, *map(complement, words))})
    return {"logical_dimension":d, "actual_frame_plus":base,
            "local_charges":local_charges, "outcome_probabilities":conditionals,
            "averaged_entanglement_fidelity":1}


def two_pair_counterexample():
    # basis 00,01,10,11; x labels both partner endpoints
    even0 = np.array([1,0,0,1])/math.sqrt(2)
    even1 = np.array([0,1,1,0])/math.sqrt(2)
    weights = np.array([0,1,1,2])
    mask = weights[:,None] == weights[None,:]
    plus,minus = [(even0+s*even1)/math.sqrt(2) for s in (1,-1)]
    delta = np.outer(plus,plus) - np.outer(minus,minus)
    assert np.allclose(mask*delta, 0)
    assert np.isclose(np.linalg.svd(delta,compute_uv=False).sum()/2,1)
    assert np.allclose(mask*np.outer(even0,even1),0)
    return {"input_trace_distance":1,"local_twirl_trace_distance":0,
            "max_Bell_fidelity_after_recovery":0.5}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    caps = [maximal_dimension(n) for n in range(1,9)]
    zero = [maximal_dimension(n,True) for n in range(1,9)]
    assert caps[:4] == [1,1,3,4] and zero[:4] == [0,1,0,3]
    values = {"n_1_to_8_global_even_after_local_twirl":caps,
              "also_zero_local_charge":zero,
              "two_pair":two_pair_counterexample(),
              "three_pair":decoder_test(3),"four_pair":decoder_test(4)}
    data = json.dumps(values, ensure_ascii=False, indent=2) + "\n"
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != data:
            raise SystemExit("1954: independent result has changed")
    else:
        with path.open("w",encoding="utf-8",newline="\n") as out:
            out.write(data)
    print("1954 independent OK", hashlib.sha256(data.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
