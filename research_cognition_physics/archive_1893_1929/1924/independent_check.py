"""Independent finite-stock test of a fixed or shared hidden colour frame."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = 3
OMEGA = np.exp(2j * np.pi / D)


def append_pair(number):
    """The even slots carry positive partners, the odd slots their physical duals."""
    return np.diag(OMEGA ** (number * np.arange(D))).reshape(-1) / np.sqrt(D)


def swap(matrix_shape, pairs):
    order = list(range(len(matrix_shape)))
    for a, b in pairs:
        order[a], order[b] = order[b], order[a]
    return order


def overlap_after_swap(psi, axes):
    return np.vdot(psi, psi.transpose(axes)).real.item()


def full_and_single(psi, indices=(0, 1)):
    i, j = indices
    total = psi.ndim
    shape = (D,) * total
    left = [(2*i, 2*j)]
    right = [(2*i+1, 2*j+1)]
    return [overlap_after_swap(psi, swap(shape, changes)) for changes in (left, right, left+right)]


def rational(x):
    return f"{x.numerator}/{x.denominator}"


def compute():
    states = [append_pair(j) for j in range(3)]
    assert np.allclose(np.array(states).conjugate() @ np.array(states).T, np.eye(3))
    marginal = sum(np.outer(v, v.conj()) for v in states) / 3.
    expected = np.diag([int(i==j)/3 for i in range(3) for j in range(3)])
    assert np.allclose(marginal, expected)
    assert np.isclose(np.trace(marginal @ marginal), 1/3)
    two_state = lambda a,b: np.kron(a,b).reshape((D,)*4)
    for i, a in enumerate(states):
        for j, b in enumerate(states):
            assert np.allclose(full_and_single(two_state(a,b)), [1/3,1/3,int(i==j)])

    # Exhaust all 3!^2 words modulo the group law on a real three-pair preparation.
    perms = list(itertools.permutations(range(3)))
    reference = np.kron(np.kron(states[0],states[0]),states[0]).reshape((D,)*6)
    labels = np.indices((D,)*6)
    exponents = labels[1]+labels[3]+labels[5]
    entries = 0
    for pos in perms:
        for neg in perms:
            indices = [axis for i,j in zip(pos,neg) for axis in (2*i,2*j+1)]
            for r in range(3):
                phase = OMEGA ** (r * exponents)
                assert np.max(abs(phase - phase.transpose(indices))) < 1e-14
                rotated = phase * reference
                assert np.isclose(np.vdot(reference,reference.transpose(indices)),
                                  np.vdot(rotated,rotated.transpose(indices)))
                entries += 1

    # The hypothetical colour compensation is fixed; an uncalibrated frame may not set it per flag.
    z = np.diag(OMEGA**np.arange(D))
    x = np.roll(np.eye(D), 1, axis=0)
    relative = x @ z @ x.conj().T
    assert np.allclose(relative, OMEGA**2*z) and not np.allclose(relative,z)
    permutation_only_stock = (3,3,3)
    flags = sum(([r]*n for r,n in enumerate(permutation_only_stock)),[])
    n = len(flags)
    observed = sum(int(i != j and a != b) for i,a in enumerate(flags) for j,b in enumerate(flags))
    odd = Fraction(observed,2*n*(n-1))
    assert odd == Fraction(3,8)
    null_single = Fraction(1,3)+Fraction(2,3)*Fraction(1,2)**3
    null_four = null_single**4
    assert null_four < Fraction(1,20)
    # Exact finite enumeration of outcomes conditioned on each fixed flag, two or three trials.
    null_two = sum((Fraction(1+int(r==0),2))**2 for r in range(3))/3
    assert null_two == Fraction(1,2) and null_two != Fraction(2,3)**2
    return {
        "documented_one_pair_joint_purity_with_persistent_hidden_frame":rational(Fraction(1,3)),
        "positive_colour_bare_swap_same_hidden_flag":rational(Fraction(1,3)),
        "whole_pair_swap_same_hidden_flag":1,
        "checked_three_pair_permutations_times_flags":entries,
        "fixed_stock_three_of_each_uniform_distinct_pair_odd":rational(odd),
        "fresh_independent_reference_one_attempt_odd":rational(Fraction(1,3)),
        "persistent_unknown_flag_two_reference_trials_all_even":rational(null_two),
        "three_references_per_shared_flag_all_even":rational(null_single),
        "four_independently_restarted_blocks_all_even":rational(null_four),
        "four_independently_restarted_blocks_all_even_decimal":round(float(null_four),10),
        "freshindependent_flag_each_of_eight_all_even":rational(Fraction(2,3)**8),
        "source_selection_bias_or_missing_outcomes":"Qualify readiness before drawing the address; include losses separately."
    }


if __name__=="__main__":
    parse=argparse.ArgumentParser()
    parse.add_argument('--check',action='store_true')
    result=compute()
    path=HERE/'independent_results.json'
    if parse.parse_args().check:
        assert json.loads(path.read_text(encoding='utf-8'))==result, 'Stored results differ'
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('1924 independent',hashlib.sha256(path.read_bytes()).hexdigest()[:12])

