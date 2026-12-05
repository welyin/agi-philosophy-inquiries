"""Use the actual 1824 birth isometry without reading its right-hand offspring."""
import argparse
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
J = np.array([[0., -1.], [1., 0.]])
I = np.eye(2)


def native_branches():
    module_file = ROOT.parent / "../archive_1818_1854/1824" / "check.py"
    spec = importlib.util.spec_from_file_location("physical_1824", module_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    code, _ = module.original()
    tensor = code.reshape(2, 2, 2)
    zeros, ones = tensor[:, 0, :], tensor[:, 1, :]
    np.testing.assert_allclose(zeros*np.sqrt(2), I, atol=2e-12)
    np.testing.assert_allclose(ones*np.sqrt(2), J, atol=2e-12)
    return zeros, ones


def histories(steps, branches):
    matrices = {0: I}
    for _ in range(steps):
        matrices = {2*word+bit: mat@previous
                    for word, previous in matrices.items() for bit, mat in enumerate(branches)}
    return matrices


def classify(steps, branches, archive):
    matrices = histories(steps, branches)
    groups = defaultdict(list)
    for word, matrix in matrices.items():
        j = word.bit_count() % 4
        expected = np.linalg.matrix_power(J, j) / 2**(steps/2)
        np.testing.assert_allclose(matrix, expected, atol=2e-12)
        groups[j, archive(word)].append(word)
    pairs = []
    for (j, marker), members in groups.items():
        pairs.extend((j, marker, a, b) for a, b in zip(members[::2], members[1::2]))
    # Pairwise recoding: both words end on the same residual register while the
    # two fresh receipt copies carry opposite computational bits.
    bell_in = np.eye(2) / np.sqrt(2)
    ghz = np.zeros(8)
    ghz[[0,7]] = 1/np.sqrt(2)
    probability = 0.
    odd_probability = Fraction(0)
    for j, _, a, b in pairs:
        wave = np.zeros((8, 2, 2), dtype=complex)
        wave[0] = matrices[a]@bell_in
        wave[7] = matrices[b]@bell_in
        projected = np.einsum("i,ijk->jk", ghz.conj(), wave)
        np.testing.assert_allclose(wave, ghz[:,None,None]*projected, atol=2e-12)
        probability += float(np.linalg.norm(projected)**2)
        parent = np.linalg.matrix_power(J, j)@bell_in
        assert abs(abs(np.vdot(parent, projected))**2 - 2/2**steps) < 1e-12
        if j%2:
            odd_probability += Fraction(2,2**steps)
    prob = Fraction(2*len(pairs),2**steps)
    assert abs(probability - float(prob)) < 1e-12
    return prob, odd_probability


def calculate():
    branches = native_branches()
    none = lambda w: 0
    minimum = []
    for k in range(1,5):
        prob, odd = classify(k, branches, none)
        minimum.append(str(prob))
    assert minimum == ["0","1/2","1/2","1"]
    records = {"previous_heat_history_only": none,
               "new_weight_mod4": lambda w:w.bit_count()%4,
               "new_exact_weight": lambda w:w.bit_count(),
               "new_first_bit": lambda w:w>>3,
               "new_first_three": lambda w:w>>1,
               "new_complete": lambda w:w}
    counted = {}
    for name, mark in records.items():
        prob, odd = classify(4, branches, mark)
        counted[name] = {"ghz_plus":str(prob), "odd_parent_and_ghz":str(odd),
                         "ghz_and_parent_return_by_8_extra_births":str(prob-odd/Fraction(256))}
    assert [a["ghz_plus"] for a in counted.values()] == ["1","1","7/8","1/2","0","0"]
    # Two births, receipt sign carried on a genuine parity reading.
    short = histories(2, branches)
    short_pairs = ((0,3,-1),(1,2,1))
    for a,b,sign in short_pairs:
        np.testing.assert_allclose(short[b], sign*short[a], atol=2e-12)
    conditional_returns = Fraction(1,2)+Fraction(1,2)*(1-Fraction(1,256))
    base = json.loads((ROOT.parent/"2391"/"independent_results.json").read_text(encoding="utf-8"))
    parity = [line["joint_three_flag_X_parity"] for line in base["phase_readouts"]]
    return {"native_parent_j_residues_at_four_births":[sum(w.bit_count()%4==j for w in range(16)) for j in range(4)],
            "max_exact_fixed_plus_by_word_count_for_1_to_4_births":minimum,
            "four_birth_protected_archives":counted,
            "two_birth_sign_label":{"even":{"label":"GHZ-","parent":"I","probability":"1/2"},
                                    "odd":{"label":"GHZ+","parent":"J","probability":"1/2"},
                                    "signed_flag_2391_parity":parity,
                                    "uncorrected_combined_2391_parity":[0]*len(parity),
                                    "uncorrected_parity_conditional_on_8_step_return":[round(-v/511,9) for v in parity],
                                    "signed_parity_yield_per_launch_if_only_returned_run":[round(v*511/512,9) for v in parity],
                                    "new_success_plus_physical_parent_by_8_extra":str(conditional_returns)},
            "assumptions":"Shelve the right code without its 1824 fine readout; reversible basis wiring, degenerate receipt code, "
                          "and parity-only syndrome. Each old archive remains untouched. Fixed-plus optimum is restricted to a "
                          "right-only basis permutation followed by a diagonal retain/reject flag and no sign correction."
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n").encode()
    target = ROOT/"independent_results.json"
    if args.check:
        assert target.read_bytes() == data
    else:
        with target.open("xb") as handle:
            handle.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
