"""Calibrate only the terminal call after proven exact public prefixes."""
import argparse
from fractions import Fraction
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
SIGNS = ("plus", "minus")


def check_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-12)


def exact(number):
    return str(Fraction(number))


def matrix_responses(projections):
    shift = np.roll(np.eye(3), 1, axis=0)
    action = np.kron(shift, shift)
    check_close(action.T @ action, np.eye(9))
    check_close(action @ projections["minus"], projections["minus"] @ action)
    ranks = {s: round(np.trace(projector).real) for s, projector in projections.items()}
    result = {}
    source = np.eye(9) / 3
    for label, unitary in (("ordinary", np.eye(9)), ("cycled", action)):
        k = {s: unitary @ projections[s] for s in SIGNS}
        check_close(sum(op.conj().T @ op for op in k.values()), np.eye(9))
        f = {}
        overlaps = {}
        outputs = {}
        for s, op in k.items():
            projection = projections[s]
            check_close(op.conj().T @ op, projection)
            state = op @ source
            vec = (projection @ source) / math.sqrt(ranks[s] / 9)
            f[s] = abs(np.vdot(vec, state))**2
            overlaps[s] = abs(np.vdot(source, state))**2
        for address in range(3):
            incoming = np.eye(9)[:, 4 * address]
            outgoing = k["plus"] @ incoming
            check_close(np.linalg.norm(outgoing), 1.)
            check_close(k["minus"] @ incoming, np.zeros(9))
            outputs[str(address)] = int(np.argmax(abs(outgoing))) // 4
        result[label] = {"terminal_loss": exact(Fraction(1-sum(f.values())).limit_denominator()),
                         "raw_double_return_per_two_ready_roots": {
                             s: exact(Fraction(overlaps[s]).limit_denominator()*Fraction(3,8)**4)
                             for s in SIGNS},
                         "same_address_terminal_output": outputs}
    assert result["ordinary"]["terminal_loss"] == "0"
    assert result["cycled"]["terminal_loss"] == "1"
    return result


def physical_standard_check(projections):
    # Six leaves and the two filtered words were constructed in the earlier round.
    prep = runpy.run_path(str(HERE.parent / "2015" / "check.py"))["data"]()
    check_close(prep["per_two_roots"]["unequal_one_preselected_sign"], 3/64)
    basis = np.eye(9, dtype=complex)
    standards = {s: (basis[:, 1] + (1 if s == "plus" else -1)*basis[:, 3])/math.sqrt(2)
                 for s in SIGNS}
    for s, vec in standards.items():
        check_close(projections[s] @ vec, vec)
        check_close(projections[SIGNS[1-SIGNS.index(s)]] @ vec, np.zeros(9))
    return Fraction(3,64)


def coverage(prefix_length, attempts):
    words = list(product(SIGNS, repeat=prefix_length))
    p = {"plus": Fraction(2,3), "minus": Fraction(1,3)}
    blind = [math.prod(p[s] for s in word) for word in words]
    assert sum(blind) == 1 and min(blind) == Fraction(1,3**prefix_length)
    size = len(words)
    # Explicit, cheap, exactly uniform marginal membership. Only the first
    # index is random. A cyclic ordering never repeats until all words occur.
    observed = [0] * size
    for start in range(size):
        for j in range(min(size, attempts)):
            observed[(start+j) % size] += 1
    assert min(observed) == max(observed) == min(size, attempts)
    fair = Fraction(1,size)
    worst = min(blind)
    return {"total_public_histories":size, "fresh_unbiased_source_min_weight":exact(worst),
            "one_uniformly_programmed_history":exact(fair),
            "single_fault_detection_with_fair_replacement":exact(1-(1-fair)**attempts),
            "single_fault_detection_uniform_start_no_replacement":exact(Fraction(min(observed),size)),
            "at_least_one_opportunity_blind_worst":float(f"{1-float(1-worst)**attempts:.12g}"),
            "at_least_one_opportunity_balanced_with_replacement":float(f"{1-float(1-fair)**attempts:.12g}"),
            "blind_worst_min_trials_for_95_percent_opportunity":math.ceil(math.log(.05)/math.log1p(-float(worst))),
            "without_replacement_min_trials_for_95_percent":(95*size+99)//100}


def calculate():
    ancestor = runpy.run_path(str(HERE.parent / "2017" / "check.py"))
    q, joint, _, _ = ancestor["sources"]()
    check_close(joint, joint[0,0]*np.eye(9))
    check_close(q, 3/8)
    ancestor["verify_cells"]()
    assert tuple(ancestor["meter"]("plus",True)) == (2,0)
    assert tuple(ancestor["meter"]("minus",True)) == (0,2)
    projs = ancestor["P"]
    result = matrix_responses(projs)
    success = physical_standard_check(projs)
    # These words have equal Hamming weights and distinct intermediate labels.
    word = ("plus","minus","plus","minus")
    reverse = word[::-1]
    hist = {s:Fraction(round(np.trace(projs[s]).real),9) for s in SIGNS}
    a = math.prod(hist[x] for x in word)
    assert word != reverse and a == math.prod(hist[x] for x in reverse)
    h = Fraction(9,64)
    raw = {s:exact(h**2 * hist[s]**2 * (1-a)) for s in SIGNS}
    return {"terminal_units":result,"mixed_words_blind_probe":{"words":[list(word),list(reverse)],
            "terminal_loss_each":exact(a),"terminal_correct_work_and_partner_per_final_pair_conditional_prefix_ready":raw,
            "forced_first_word_detection_vs_reverse":[1,0]},
            "resource_per_two_ready_trees":{"each_reusable_chosen_standard":exact(success),
              "terminal_named_equal_address":exact(h/9), "terminal_any_known_equal_address":exact(h/3),
              "both_reusable_standards_first_attempts":exact(success**2),
              "raw_first_attempt_both_standards_and_terminal_any_equal_address":exact(success**2*h/3),
              "expected_two_root_attempts_for_both_buffered_standards":exact(2/success)},
            "six_early_calls_20_restarts":coverage(6,20)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2, ensure_ascii=False)+"\n").encode()
    output = HERE / "independent_results.json"
    if args.check:
        if json.loads(output.read_bytes()) != json.loads(data):
            raise ValueError("Changed terminal physical or coverage result")
    else:
        output.write_bytes(data)
    print("2022 independent",hashlib.sha256(data).hexdigest()[:12])
