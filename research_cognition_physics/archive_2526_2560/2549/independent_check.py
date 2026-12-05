"""Finite-range matched sources, a physical spin relay and an exchange work test."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction
from pathlib import Path


RESULT = Path(__file__).with_name("independent_results.json")


def word_mass(word, p):
    plus = word.count(1)
    minus = len(word) - plus
    return (p**plus * (1-p)**minus + p**minus * (1-p)**plus) / 2


def sign_correlations(block, p, max_distance):
    k = block - 1
    histories = list(itertools.product((-1, 1), repeat=k))
    signed = {h: word_mass(h, p) * h[-1] for h in histories}
    actual = {h: word_mass(h, p) for h in histories}
    correlations = [Fraction(1)]
    for _ in range(max_distance):
        new = dict.fromkeys(histories, Fraction())
        stationary = dict.fromkeys(histories, Fraction())
        for h in histories:
            for s in (-1, 1):
                prob = word_mass(h+(s,), p) / word_mass(h, p)
                expected = h[1:] + (s,)
                new[expected] += signed[h] * prob
                stationary[expected] += actual[h] * prob
                assert actual[h] * prob == word_mass(h+(s,), p)
        assert stationary == actual
        signed = new
        correlations.append(sum(v * h[-1] for h, v in signed.items()))
    return correlations


def extraction(q, exchange_gap):
    return math.log(4) - math.log(3 + math.exp(-exchange_gap)) - exchange_gap*q


def calculate():
    p, r, d = Fraction(4, 5), 4, 8
    u = 2*p - 1
    correlations = sign_correlations(r, p, d)
    assert correlations[1:r] == [u*u]*(r-1)
    first_order = sign_correlations(2, p, d)
    assert first_order == [u**(2*k) for k in range(d+1)]
    origin_q = (1 - u*u)/4
    other_q = (1 - correlations[-1])/4
    q1, q2 = float(origin_q), float(other_q)
    gap = math.log((1-q1)/(3*q1))
    exchange_a, exchange_b = extraction(q1, gap), extraction(q2, gap)
    assert abs((exchange_a - exchange_b) - gap * (q2-q1)) < 2e-15
    error_swap, error_read = 0.001, 0.001
    arm_bound = (d-1)*error_swap + error_read
    difference = q2-q1
    n_independent = math.ceil(math.log(2/0.05)/(2*(difference/2-arm_bound)**2))
    wires = list(range(d+1))
    for i in range(d-1):
        wires[i], wires[i+1] = wires[i+1], wires[i]
    assert wires[-2:] == [0, d]
    for i in reversed(range(d-1)):
        wires[i], wires[i+1] = wires[i+1], wires[i]
    assert wires == list(range(d+1))
    return {"input": {"u":float(u), "matched_contiguous_sites":r,
                      "separation":d, "received_pairs_per_disjoint_sites":d+1},
            "order_three_markov_correlations_d0_through_d8":[round(float(c), 11) for c in correlations],
            "q_ancestral":float(origin_q), "q_markov":round(q2,11),
            "singlet_gap_kBT":round(gap,11),
            "net_ideal_extracted_work_kBT_per_pair": [round(exchange_a,11), round(exchange_b,11)],
            "expected_quench_payment_kBT_per_pair":[round(gap*q1,11),round(gap*q2,11)],
            "one_forward_swap_half_diamond_and_absolute_meter_errors":[error_swap,error_read],
            "guaranteed_difference_in_detector_rate":round(difference-2*arm_bound,11),
            "sufficient_independent_whole_runs_per_source_union_error_0.05":n_independent,
            "total_gates_for_return_per_pair":2*(d-1)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.dumps(calculate(),ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    if args.check:
        if RESULT.read_text(encoding="utf-8") != data:
            raise SystemExit("stored results differ")
    else:
        RESULT.write_bytes(data.encode("utf-8"))
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])
