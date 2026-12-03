"""Spin-resolved extraction from the same recursive word, including its unknown partner."""
import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def weights(k):
    return [Fraction(comb(2*k,k-j)-(comb(2*k,k-j-1) if j<k else 0),comb(2*k,k))
            for j in range(k+1)]


def budgets(k, ell):
    source = weights(k)
    target = weights(ell)
    fixed = min(source[j]/w for j,w in enumerate(target))
    available = [sum(source[h:ell+1:2]) for h in (0,1)]
    flexible = 2 * min(available)
    return fixed,flexible


def coupled(word):
    # Path records twice the total spin after each addition, in one consistent CG convention.
    paths = {():1.}
    magnetization = 0
    for bit in word:
        sign = 1 if bit == "1" else -1
        updated = {}
        for path, amplitude in paths.items():
            spin = path[-1] if path else 0
            same = sign*magnetization
            larger = sqrt((spin+same+2)/(2*(spin+1)))
            updated[path+(spin+1,)] = amplitude*larger
            if spin>0 and spin>same:
                smaller = -sign*sqrt((spin-same)/(2*(spin+1)))
                updated[path+(spin-1,)] = amplitude*smaller
        paths = updated
        magnetization += sign
    assert magnetization==0 and abs(sum(x*x for x in paths.values())-1)<1.e-12
    return paths


def complement(word):
    return "".join("1" if bit=="0" else "0" for bit in word)


def by_spin(word):
    plus, minus = coupled(word),coupled(complement(word))
    blocks = defaultdict(list)
    for path in sorted(set(plus)|set(minus)):
        blocks[path[-1]//2].append([plus.get(path,0.),minus.get(path,0.)])
    return {j:np.array(rows) for j,rows in blocks.items()}


def check_filter(source,target,desired,success):
    # Rectangular reduced blocks act on multiplicities, with identity on the entire spin irrep.
    gram = np.zeros((2,2))
    for j,wanted in enumerate(desired):
        inp = source[j]
        output = target[j]
        a = np.linalg.norm(inp[:,0])**2
        b = np.linalg.norm(output[:,0])**2
        rate = float(success*wanted)/a
        assert rate <= 1+1.e-12
        # The first eight output slots carry four scalar pairs; their normalized
        # spin-coupling prefix (1,0) repeated four times is implicit.
        out_vector = output[:,0]/sqrt(b)
        actual = sqrt(rate)*np.outer(out_vector, (inp[:,0]/sqrt(a)) @ inp)
        expected = sqrt(float(success*wanted)/b)*output
        np.testing.assert_allclose(actual, expected, atol=2.e-13)
        gram += actual.T @ actual
    np.testing.assert_allclose(gram, float(success)*np.eye(2), atol=2.e-12)


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    v = cfg["four_leaf_word"]
    word = "".join(v if b=="direct" else complement(v) for b in cfg["blocks"])
    retained = word[8:]
    k, ell = len(word)//2, len(retained)//2
    a,b = weights(k),weights(ell)
    in_blocks, out_blocks = by_spin(word), by_spin(retained)
    for j, block in in_blocks.items():
        expected = float(a[j])*np.array([[1,(-1)**(k+j)],[(-1)**(k+j),1]])
        np.testing.assert_allclose(block.T@block,expected,atol=1.e-12)
    assert word.count("1")==complement(word).count("1")==k
    bell = np.array([1,0,0,1])/sqrt(2)
    target_bell = np.outer(bell,bell)
    rotated = np.diag(np.kron([1,1], [1,-1]))
    axial_twirl = (target_bell+rotated@target_bell@rotated)/2
    assert np.linalg.matrix_rank(axial_twirl) == 2
    np.testing.assert_allclose(bell@axial_twirl@bell,.5)
    fixed, flexible = budgets(k,ell)
    accessible = [sum(a[h:ell+1:2]) for h in (0,1)]
    new = [a[j]/(2*accessible[j%2]) for j in range(ell+1)]
    check_filter(in_blocks,out_blocks,b,fixed)
    check_filter(in_blocks,out_blocks,new,flexible)
    assert fixed==Fraction(5,9) and flexible==Fraction(92,99)
    menu=[]
    nine = cfg["compiled_nine_leaf_probability"]
    optimum = Fraction(cfg["two_pulse_upper_numerator"],cfg["two_pulse_upper_denominator"])
    for leaves in cfg["alternative_leaf_counts"]:
        t=leaves//2
        fixed_t,free_t=budgets(t,t-cfg["pairs_to_release"])
        menu.append({"initial_leaves":leaves,"retained_leaves":leaves-8,
                     "fixed_residual_word_probability":str(fixed_t),
                     "any_reversible_residual_probability":str(free_t),
                     "source_and_compiled_word_probability":round(float(free_t)*nine,10)})
    return {"magnetic_numbers_of_two_input_words":[0,0],
            "Bell_overlap_after_single_spin_axial_twirl":.5,
            "source_spin_probabilities_by_J":[str(w) for w in a],
            "retained_original_spin_probabilities_by_J":[str(w) for w in b],
            "total_available_even_odd_spin_before_equalizing":[str(w) for w in accessible],
            "best_fixed_word_extraction":str(fixed), "best_recoded_extraction":str(flexible),
            "two_pulse_and_16_leaf_recoded_upper":str(flexible*optimum),
            "conditional_trace_distance_below_which_raw_one_fifth_is_still_excluded":
                str((Fraction(1,5)-flexible*optimum)/(Fraction(1,5)+flexible)),
            "no_cross_links_ready_word":str(Fraction(16,81)),
            "minimum_extraction_for_unconditional_one_fifth_with_fixed_pulses":round(.2/nine,10),
            "supply_menu":menu}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=data:
            raise SystemExit("2275 spin budgets changed")
    else:
        path.write_bytes(data)
    print("2275",sha256(data).hexdigest()[:12])
