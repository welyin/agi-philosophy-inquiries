"""Three equal-gap thermal carriers. Audit joint initial laws with fixed pair marginals."""

import argparse
import hashlib
import itertools
import json
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path


BITS = tuple(itertools.product((0, 1), repeat=3))
INIT = (F(1, 4), F(2, 5), F(2, 5))


def product(bits):
    prob = F(1)
    for bit, rate in zip(bits, INIT):
        prob *= rate if bit else 1 - rate
    return prob


def perturbed(param):
    return {i: product(i) + (-1)**sum(i)*param for i in BITS}


def marginal(pdf, read):
    out = defaultdict(F)
    for bits, p in pdf.items():
        out[read(bits)] += p
    return dict(out)


def energy_path(state, switches):
    c, h1, h2 = state
    first = h1 if switches[0] else c
    end = h2 if switches[1] else first
    out_h1 = c if switches[0] else h1
    out_h2 = first if switches[1] else h2
    assert sum(state) == end + out_h1 + out_h2
    return first-c, end-first, (out_h1, out_h2, end)


def evaluate():
    product_law = perturbed(F(0))
    lower = -min(p for i, p in product_law.items() if sum(i) % 2 == 0)
    upper = min(p for i, p in product_law.items() if sum(i) % 2 == 1)
    rows = []
    for param in (lower, F(0), upper):
        pdf = perturbed(param)
        assert sum(pdf.values()) == 1 and min(pdf.values()) >= 0
        for i, j in itertools.combinations(range(3), 2):
            read = lambda state: (state[i], state[j])
            assert marginal(pdf, read) == marginal(product_law, read)
        for switches in itertools.product((0, 1), repeat=2):
            def old_read(state):
                d1, d2, _ = energy_path(state, switches)
                return state[0], state[0]+d1+d2, (-1)**sum(switches)
            assert marginal(pdf, old_read) == marginal(product_law, old_read)

        receipts = marginal(pdf, lambda s: energy_path(s, (1, 1))[:2])
        triple = F(0)
        cov = F(0)
        mean1 = mean2 = F(0)
        for state, p in pdf.items():
            q1, q2, (a, b, c) = energy_path(state, (1, 1))
            assert (b-a, c-b) == (q1, q2)
            cov += p*q1*q2
            mean1 += p*q1
            mean2 += p*q2
            triple += p*q1*q1*q2
        assert cov == -F(6,25) and mean1 == F(3,20) and mean2 == 0
        assert triple == -F(3,25)+2*param
        zero = sum(p for q,p in receipts.items() if sum(q) == 0)
        rows.append({
            "lambda": str(param), "conditional_11_plus_minus": str(receipts[(1,-1)]),
            "conditional_11_minus_plus": str(receipts[(-1,1)]),
            "conditional_11_net_zero": str(zero), "mean_q1_squared_times_q2": str(triple),
            "mean_q1q2": str(cov), "return_after_real_positive_leg_among_net_zero":
                str(receipts[(1,-1)] / zero),
        })
    # Same fixed sign-free alignment batch as round 2495, rounded there for readability.
    prior11 = 0.07407501115
    span = float(2*(upper-lower))
    return {"energy_unit": "one common gap; reported q_i are in gap units",
            "cold_hot_hot": [str(v) for v in INIT], "rows": rows,
            "same_phase_coarse_11_prior_rounded": prior11,
            "full_batch_signed_witness_span": round(prior11*span, 12),
            "conditional_signed_witness_span": span}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    candidate = json.dumps(evaluate(), ensure_ascii=False, indent=2, sort_keys=True)+"\n"
    dest = Path(__file__).with_name("independent_results.json")
    if options.check:
        if dest.read_text(encoding="utf-8") != candidate:
            raise SystemExit("2497 independent results differ")
    else:
        with dest.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(candidate)
    print("2497 independent", hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:12])
