"""Verify shared pulses on two unobserved stocks and the effect of public checkpoints."""
import argparse
from collections import Counter
from fractions import Fraction
import importlib.util
from itertools import product
import json
from math import comb, cos, floor, pi, sin, sqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
I = np.eye(2)


def pulse(rate, duration, phase):
    axis = cos(phase) * X + sin(phase) * Y
    return cos(rate * duration) * I - 1j * sin(rate * duration) * axis


def pulse_witness():
    seed_path = HERE.parent / "2221/check.py"
    spec = importlib.util.spec_from_file_location("implemented_birth_and_delivery", seed_path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    encoder = old.birth_encoder()
    cfg = json.loads((HERE.parent / "2221/inputs.json").read_bytes())["finite_reaction"]
    # Entries are ordered by actual time; negative y is obtained with phase -pi/2.
    sequence = [(pi/24, 0), (pi/4, -pi/2), (pi/2, 0), (pi/2, 5*pi/24), (pi/4, pi/2)]
    target = pulse(1, pi/4, 0)
    test_stocks = (5, 12)
    correction = [np.diag([1, 1j]), np.diag([1j, 1])]
    for stock, sign in zip(test_stocks, (-1, 1)):
        outputs = old.forward_gates(cfg, stock)
        assert outputs == [(3, stock - 3, 6), (3, stock - 5, 8)]
        assert all(work + received == stock + 3 for _, work, received in outputs)
        rate = sqrt((stock - 3)*(stock - 4)/2)
        total = I.copy()
        for duration, phase in sequence:
            total = pulse(rate, duration, phase) @ total
        assert np.allclose(total, sign * target, atol=2e-14, rtol=0)
        for row in (0, 1):
            corrected = np.kron(correction[row] @ np.diag(total[row]), I)
            # Test both the action on the original code and absence of leakage.
            assert np.allclose(corrected @ encoder, sign * encoder / sqrt(2), atol=2e-14, rtol=0)

    rates = [sqrt((s - 3)*(s - 4)/2) for s in test_stocks]
    assert rates == [1, 6]
    angles = np.linspace(0, pi, 30001)
    max_visibility = cos(pi/14)
    achieved = np.minimum(abs(np.sin(angles)), abs(np.sin(6*angles))).max()
    assert abs(achieved - max_visibility) < 1e-4
    assert abs(min(sin(3*pi/7), sin(18*pi/7)) - max_visibility) < 1e-14
    # Every duration refers to the normalized slow coupling. Rates and time errors matter.
    length = sum(duration for duration, _ in sequence)
    assert abs(length - 37*pi/24) < 1e-14
    return {"unmeasured_stock_values": list(test_stocks), "relative_couplings": rates,
            "one_constant_axis_best_worst_Bell_fidelity": round((1+max_visibility)/2, 12),
            "shared_sequence_pulse_count": len(sequence), "corrected_Bell_fidelity_both_stocks": 1,
            "normalized_total_duration_over_pi": "37/24",
            "unitary_error_bound_if_all_pulse_areas_within_0.1_percent": round(6*length*.001, 12)}


def checkpoint_witness():
    result = {}
    for blocks in ((6,), (3, 3), (2, 2, 2), (1,)*6):
        measured = Counter()
        for word in product(range(2), repeat=sum(blocks)):
            # Both meters are read physically, after each listed block.
            work, radiation, offset, readouts = 40, 1, 0, []
            for length in blocks:
                for bit in word[offset:offset+length]:
                    work -= 3+2*bit
                    radiation += 6+2*bit
                readouts.append((work, radiation))
                offset += length
            measured[tuple(readouts)] += 1
        predicted = sorted(np.prod([comb(length,w) for length,w in zip(blocks,weights)])
                           for weights in product(*(range(b+1) for b in blocks)))
        assert sorted(measured.values()) == predicted
        capacity = max(measured.values())
        assert capacity == np.prod([comb(b, floor(b/2)) for b in blocks])
        result["+".join(map(str,blocks))] = capacity
    # For one admissible non-central class, compare initial-stock sum with forward simulation.
    raw, ready = Fraction(0), Fraction(0)
    for n,r in product(range(16),range(25)):
        weight = Fraction(4,5)**n * Fraction(3,5)**r
        raw += weight
        states = []
        for word in ((0,0,1), (0,1,0), (1,0,0)):
            w,h = n,r
            for bit in word:
                w -= 3+2*bit
                h += 6+2*bit
                if w < 0 or h > 24:
                    break
            else:
                states.append((w,h))
        if states:
            assert len(states) == 3 and len(set(states)) == 1
            ready += weight
    closed = ((Fraction(4,5)**11-Fraction(4,5)**16)/(1-Fraction(4,5)**16)
              * (1-Fraction(3,5)**5)/(1-Fraction(3,5)**25))
    assert ready/raw == closed
    return {"six_transfers_largest_quantum_sector_by_public_checkpoint_schedule": result,
            "three_transfer_rank_three_full_source_acceptance": str(closed),
            "acceptance_decimal": round(float(closed), 12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = {"shared_pulses": pulse_witness(), "public_readout": checkpoint_witness()}
    if args.check:
        assert data == json.loads((HERE / "independent_results.json").read_bytes())
        print("2225 independent verification: physical delivery, shared five pulses, checkpoint ranks and thermal acceptance.")
    else:
        print(json.dumps(data, indent=2))
