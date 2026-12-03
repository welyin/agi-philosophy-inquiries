"""Exact fixed-block yield and finite-clock reports for the 1987 source."""
import argparse
import cmath
import hashlib
import json
from fractions import Fraction
from itertools import product
from math import comb, log2, pi, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def success(n, m):
    width = 1 << m
    accepted = sum((comb(n, k) // width) * width * 3**k for k in range(n + 1))
    return Fraction(accepted, 4**n)


def amplitude(word, s, theta):
    n, k = len(word), sum(word)
    return cmath.exp(-1j*s*n*theta) * (0.5 ** (n-k)) * (1j*s*sqrt(3)/2)**k


def verify_source(theta):
    # Keep the reference as a ket, comparing its two columns at every word.
    max_error = 0.
    for n in range(1, 9):
        grouped = {}
        for word in product((0, 1), repeat=n):
            k = sum(word)
            grouped.setdefault(k, []).append(word)
            wait = (-n*theta + (k % 2)*pi/2) % pi
            plus = amplitude(word, 1, theta)*cmath.exp(-1j*wait)
            minus = amplitude(word, -1, theta)*cmath.exp(1j*wait)
            max_error = max(max_error, abs(plus-minus))
        for m in range(1, n + 1):
            width = 1 << m
            observed = Fraction()
            for k, words in grouped.items():
                for u in range(len(words)//width):
                    block = words[u*width:(u+1)*width]
                    assert len(block) == width
                    for s in (-1, 1):
                        assert all(amplitude(w,s,theta) == amplitude(block[0],s,theta)
                                   for w in block)
                    observed += Fraction(width * 3**k, 4**n)
            assert observed == success(n, m)
    assert max_error < 1e-13


def verify_remote_cnot():
    # a,b are the local halves of an ideal Bell pair. Bob measures b in X.
    for forward, backward in product((0,1), repeat=2):
        for x, y in product((0,1), repeat=2):
            terms = {}
            for bell in range(2):
                measured_a = bell ^ x
                if measured_a != forward:
                    continue
                b_after = bell ^ forward
                target = y ^ b_after
                phase = (-1)**(backward * (b_after+x))
                terms[x, target] = terms.get((x, target), 0) + Fraction(phase, 2)
            assert terms == {(x, x ^ y): Fraction(1, 2)}


def calculate(data):
    theta = pi * Fraction(*data["pulse_theta_in_pi"])
    verify_source(theta)
    verify_remote_cnot()
    h = -sum(p*log2(p) for p in (.25, .75))
    points = [{"n": n, "m": m, "source_success": float(success(n,m))}
              for n,m in data["finite_examples_n_m"]]
    case = data["deadline_example"]
    n, m = case["serial_resource_passes_per_lane"], case["fixed_output_gates_per_accepted_lane"]
    lanes, r = case["independent_bidirectional_lanes"], case["dual_rail_trials_per_public_bit"]
    bits = case["source_pages"] + case["classical_bits_per_remote_cnot"]*m
    directly_read = Fraction(*data["neutral_reader_click_if_one"])
    bit_report = 1 - (1 - directly_read)**r
    qualify = success(n,m)
    complete = qualify * bit_report**bits
    return {
        "ideal_limit_bell_or_exact_cnot_per_raw_pair": round(h, 12),
        "source_examples": points,
        "cut_deadline": {
            "raw_pair_uses": n*lanes,
            "signed_carrier_crossings_each_direction": n*lanes,
            "certified_source_probability_each_lane": float(qualify*bit_report**case["source_pages"]),
            "all_pages_read_given_source_success": float(bit_report**bits),
            "all_gates_completed_each_lane": float(complete),
            "both_lanes_complete_under_independent_errors": float(complete**lanes),
            "mean_gates_in_fully_completed_lanes": float(lanes*m*complete),
            "reserved_public_bits_across_lanes": lanes*bits,
            "reserved_reader_doublets_across_lanes": lanes*2*r*bits,
            "resource_raw_entropy_upper_expected_gates": round(n*lanes*h, 10),
            "loss_of_single_deadline_batch_does_not_retry_unknown_input": True
        },
        "cross_checks": {"words_and_pairs_through_n": 8, "remote_cnot_exact_kraus_branches": 4}
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    payload = json.dumps(calculate(data), indent=2, ensure_ascii=False) + "\n"
    output = HERE/"results.json"
    if opts.check:
        if output.read_text(encoding="utf-8") != payload:
            raise SystemExit("stored results differ")
    else:
        output.write_text(payload, encoding="utf-8")
    print("1990", hashlib.sha256(payload.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
