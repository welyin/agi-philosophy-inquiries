"""Independent joint-witness checks: a remote herald cannot replace a local arrival flag."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


def clock_envelope():
    quarter = Fraction(1, 4)
    good = []
    bad = []
    for e, bell, narrow, wide in itertools.product((0, 1), repeat=4):
        if narrow > wide:
            continue
        score = bell * narrow - quarter * wide
        ideal = bell * e - quarter * e
        (bad if narrow > e or e > wide else good).append(score - ideal)
    assert max(good) == 0 and max(bad) == 3 * quarter
    return {"largest_change_on_good_bracket": str(max(good)),
            "largest_change_on_a_bad_bracket": str(max(bad)),
            "tested_local_truth_rows": len(good) + len(bad)}


def uncommunicated_label():
    # Ordering R,S at sender input and A,B for the pre-established pair.
    bells = np.array([[1,0,0,1], [1,0,0,-1], [0,1,1,0], [0,1,-1,0]]) / np.sqrt(2)
    phi = np.kron(bells[0], bells[0]).reshape(2, 2, 2, 2)
    unconditional = np.zeros((4, 4))
    probs = []
    correct = []
    for vector in bells:
        # Contraction only on S,A (sender). The receiving site has no such readout.
        rb = np.einsum("sa,rsab->rb", vector.reshape(2,2), phi).reshape(-1)
        density = np.outer(rb, rb)
        unconditional += density
        probs.append(np.trace(density))
        correct.append(bells[0] @ density @ bells[0])
    assert np.allclose(unconditional, np.eye(4) / 4)
    assert np.allclose(probs,[.25]*4)
    assert np.allclose(correct,[.25,0,0,0])
    return {"local_unconditional_Bell_probability":"1/4",
            "sender_yes_probability":"1/4","joint_Bell_and_sender_yes":"1/4",
            "spurious_zero_budget_excess_if_sender_flag_used":"3/16"}


def identical_marginals():
    # Entries are B and fail in each named completion-time bin, all starts included.
    legal = [[Fraction(1,8),Fraction(3,8)],[Fraction(1,2),Fraction(0)]]
    bypass = list(reversed(legal))
    def summarize(rows):
        early = sum(rows[0])
        bell = sum(row[0] for row in rows)
        return early,bell,rows[0][0]-early/4
    a,b = summarize(legal),summarize(bypass)
    assert a[:2]==b[:2] and a[2]==0 and b[2]==Fraction(3,8)
    return {"early_rate":str(a[0]),"overall_Bell_rate":str(a[1]),
            "early_joint_excess_legal":str(a[2]),"early_joint_excess_bypass":str(b[2])}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    data={"round":2727,"clock_flags":clock_envelope(),"late_sender_label":uncommunicated_label(),
          "same_marginals":identical_marginals()}
    raw=(json.dumps(data,ensure_ascii=False,indent=2)+"\n").encode()
    target=Path(__file__).with_name("independent_results.json")
    if opts.check:
        assert target.read_bytes()==raw
    else:
        target.write_bytes(raw)
    print("2727 independent verified",hashlib.sha256(raw).hexdigest()[:12])
