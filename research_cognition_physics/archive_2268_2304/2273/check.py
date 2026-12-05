"""Test total-spin projections and the joint record of recursive covariant splits."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def fixed_weight(length, ones):
    return [word for word in range(1 << length) if word.bit_count() == ones]


def raising(length, source, target):
    index = {word: row for row, word in enumerate(target)}
    operator = np.zeros((len(target), len(source)))
    for col, word in enumerate(source):
        for site in range(length):
            bit = 1 << site
            if not word & bit:
                operator[index[word | bit], col] = 1
    return operator


def evaluate_word(length):
    m = (length - 1)//2
    # Plus root under m substitutions of the inherited (+,-,+) rule. Any
    # permutation of its named leaves has the same collective-spin projector.
    source = fixed_weight(length, m+1)
    higher = fixed_weight(length, m+2)
    lower = fixed_weight(length, m)
    original = sum(1 << i for i in range(0, length, 2))
    index = source.index(original)
    a = raising(length, source, higher)
    proj = np.eye(len(source)) - a.T @ np.linalg.solve(a@a.T, a)
    probability = 2/(m+2)
    np.testing.assert_allclose(np.diag(proj), probability, atol=1.e-12)
    state = proj[:,index]/np.sqrt(probability)
    low_state = raising(length, lower, source).T@state
    assert abs(np.linalg.norm(low_state)-1)<1.e-13
    flipped = ((1 << length)-1) ^ original
    assert abs(low_state[lower.index(flipped)]-(-1)**m*state[index])<1.e-13
    groups = np.zeros(m+1)
    for word, amplitude in zip(source, state):
        groups[(original & ~word).bit_count()] += amplitude**2
    expected = [2*(m+1-r)/((m+1)*(m+2)) for r in range(m+1)]
    np.testing.assert_allclose(groups, expected, atol=1.e-13)
    isometry = np.zeros((1<<length, 2))
    isometry[source,1] = state
    isometry[lower,0] = low_state
    np.testing.assert_allclose(isometry.T@isometry, np.eye(2), atol=1.e-13)
    # Across the two physically specified groups, count nonzero Schmidt weights.
    group_axes = list(range(0,length,2)) + list(range(1,length,2))
    bipartite = isometry[:,1].reshape((2,)*length).transpose(group_axes).reshape(2**(m+1),2**m)
    weights = np.linalg.svd(bipartite, compute_uv=False)**2
    np.testing.assert_allclose(weights[:m+1], expected, atol=1.e-13)
    assert np.sum(weights[m+1:])<1.e-13
    row = {"leaves": length, "spin_half_multiplicity": int(round(np.trace(proj))),
           "best_complete_word_probability": round(probability,12),
           "minimum_single_crossing_dimension_at_optimum":m+1,
           "dimension_two_cut_upper_bound":round(float(probability*sum(weights[:2])),12),
           "paired_error_probabilities":[round(float(v),12) for v in groups],
           "fixed_phase_partner_overlap_squared":
               round(float(abs(state[index] + low_state[lower.index(flipped)])**2/4),12)}
    assert row["spin_half_multiplicity"] == comb(length,m)-comb(length,m-1)
    return isometry, row


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    data = [evaluate_word(n) for n in cfg["tested_lengths"]]
    ternary = data[0][0]
    assert ternary.shape == (8,2)
    # The actual 9-port map and finite common frame rotation, no rank approximation.
    nested = np.kron(np.kron(ternary,ternary),ternary) @ ternary
    nine_word = int("101010101",2)
    assert abs(abs(nested[nine_word,1])**2 - (2/3)**4)<1.e-13
    rx = np.array([[np.cos(.27),-1j*np.sin(.27)],[-1j*np.sin(.27),np.cos(.27)]])
    rz = np.diag(np.exp(1j*np.array([-.43,.43])))
    for u in (rx,rz,rx@rz):
        physical = np.kron(np.kron(u,u),u)
        np.testing.assert_allclose(physical@ternary,ternary@u,atol=2.e-14)
    rows = []
    for h in cfg["tree_depths"]:
        leaves = 3**h
        splits = (leaves-1)//2
        rows.append({"ternary_depth":h, "leaves":leaves, "ternary_splits":splits,
                     "best_one_operation_probability": round(4/(leaves+3),12),
                     "best_recursive_probability":float(f"{(2/3)**splits:.12g}")})
    return {"global_same_representation_checks":[row for _, row in data],
            "recursive_comparison":rows, "nine_port_explicit_isometry_passed":True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    payload = (json.dumps(run(), indent=2)+"\n").encode()
    target = HERE/"results.json"
    if parser.parse_args().check:
        if payload != target.read_bytes():
            raise SystemExit("2273 covariant tree check differs")
    else:
        target.write_bytes(payload)
    print("2273", sha256(payload).hexdigest()[:12])
