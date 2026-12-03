"""A six-piece detector test of a hidden full-piece interchange flag."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def six_piece_root():
    root = np.zeros((6,)*6)
    for word in itertools.permutations(range(6)):
        inversions = sum(x > y for i, x in enumerate(word) for y in word[i+1:])
        root[word] = (-1)**inversions/math.sqrt(720)
    return root


def weak_24(state):
    # Each one-piece index is 2*colour+weak. The named addresses are 1-based.
    split = state.reshape((3, 2)*6)
    return split.swapaxes(3, 7).reshape((6,)*6)


def parity(state, even=True):
    swapped = state.swapaxes(0, 1)
    return (state + swapped)/2 if even else (state - swapped)/2


def weight(state):
    return float(np.vdot(state, state).real)


def round10(x):
    return round(float(x), 10) or 0.


def run():
    root = six_piece_root()
    assert np.isclose(weight(root), 1) and np.isclose(weight(parity(root)), 0)
    prepared = weak_24(root)
    pre_even, pre_odd = parity(prepared), parity(prepared, False)
    p, q = weight(pre_even), weight(pre_odd)
    assert np.allclose([p, q], [.6, .4])
    undo_even, undo_odd = weak_24(pre_even), weak_24(pre_odd)
    overlap_even, overlap_odd = np.vdot(root, undo_even), np.vdot(root, undo_odd)
    final_even_even, final_even_odd = parity(undo_even), parity(undo_odd)
    settings = []
    for gamma in (1., 0., -1., 1j, .3+.4j):
        root_return = (abs(overlap_even)**2+abs(overlap_odd)**2
                       +2*(gamma*overlap_even*np.conj(overlap_odd)).real)
        even_return = (weight(final_even_even)+weight(final_even_odd)
                       +2*(gamma*np.vdot(final_even_odd, final_even_even)).real)
        assert np.isclose(root_return, (13+12*complex(gamma).real)/25)
        assert np.isclose(even_return, 3*(1-complex(gamma).real)/10)
        settings.append({"pointer_overlap":[float(complex(gamma).real),float(complex(gamma).imag)],
                         "full_six_return":round10(root_return),
                         "named_pair_even":round10(even_return)})
    # Filter both sectors to equiprobability, without storing which of them passed.
    balanced = (math.sqrt(q/p)*pre_even+pre_odd)
    assert np.isclose(weight(balanced), .8)
    return {"round":2576,"data_kind":"predictions on the paid six-piece model",
            "untouched_calibration_false_even":round10(weight(parity(root))),
            "weak_exchange_24_then_parity_12":[round10(p),round10(q)],
            "return_settings":settings,
            "partner_balancing_acceptance_per_prepared_root":round10(weight(balanced)),
            "balanced_old_partner_fidelity_when_pointer_orthogonal":.5,
            "even_frequency_margin_to_distinguish_ideal_and_hidden_flag":.15}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    raw = (json.dumps(run(), indent=2)+"\n").encode()
    out = Path(__file__).with_name("independent_results.json")
    if ap.parse_args().check:
        if out.read_bytes() != raw:
            raise SystemExit("2576 independent results mismatch")
    else:
        out.write_bytes(raw)
    print("2576 independent", hashlib.sha256(raw).hexdigest()[:12])
