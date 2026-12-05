"""Check a reversible one-quantum mechanical loan from the actual four-state receiver."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=0)


def binding_map():
    """Form the three 2291 resonances directly on motionless packages and bank."""
    words = list(permutations(range(3)))
    basis = np.eye(6)
    positive = np.ones(6) / np.sqrt(6)
    signs = [(-1) ** sum(w[i] > w[j] for i in range(3) for j in range(i+1, 3))
             for w in words]
    negative = np.array(signs) / np.sqrt(6)
    upper = np.outer(positive, positive)
    lower = np.outer(negative, negative)
    middle = basis - upper - lower
    bank = np.eye(4)
    states = np.kron(basis[:, :2], bank[:, :1])
    for word, source, target in [(words[0], 0, 1), (words[1], 0, 2), (words[0], 1, 3)]:
        drive = np.diag([sum(u == v for u, v in zip(w, word)) - 1 for w in words])
        down = middle @ drive @ upper + lower @ drive @ middle
        step = np.kron(down, np.outer(bank[:, target], bank[:, source]))
        generator = step + step.T
        states = (np.eye(24) - 1j*generator - generator @ generator) @ states
    encoded = np.kron(negative, bank) @ states
    close(states, np.kron(negative[:, None], encoded))
    close(encoded.conj().T @ encoded, np.eye(2))
    return encoded


def loan(encoded, slots, transfers):
    bank = np.eye(4)
    latch = np.eye(slots + 1)
    energy = np.diag(np.add.outer([0, 1, 1, 2], [0] + [1]*slots).ravel())
    idle = np.kron(encoded, latch[:, :1])
    unitary = np.eye(energy.shape[0], dtype=complex)
    for from_bank, to_bank, receiving_slot, angle in transfers:
        start = np.kron(from_bank, latch[:, 0])
        stop = np.kron(bank[:, to_bank], latch[:, receiving_slot])
        coupling = np.outer(start, stop.conj()) + np.outer(stop, start.conj())
        close(coupling @ energy, energy @ coupling)
        pulse = (np.eye(energy.shape[0]) - 1j*np.sin(angle)*coupling
                 + (np.cos(angle)-1) * (coupling @ coupling))
        unitary = pulse @ unitary
    close(unitary.conj().T @ unitary, np.eye(len(energy)))
    high = np.kron(bank, np.diag([0]+[1]*slots))
    raised = high @ unitary @ idle
    effect = raised.conj().T @ raised
    return idle, unitary.conj().T @ raised, effect


def run():
    source = json.loads((HERE.parent / "2291" / "inputs.json").read_text(encoding="utf-8"))
    assert source["work_levels"] == [0, 3, 6] and source["business_words"] == ["012", "021"]
    ready_fixed = Fraction(source["ordered_and_parent_ready"])
    ready_bit = ready_fixed / 2
    code = binding_map()
    minus = np.array([1., -1.])/np.sqrt(2)
    plus = np.array([1., 1.])/np.sqrt(2)
    middle = np.diag([0, 1, 1, 0])
    bank = np.eye(4)
    close(np.outer(code[0].conj(), code[0]), np.outer(minus, minus)/3)
    close(np.outer(code[3].conj(), code[3]), np.outer(plus, plus)/3)
    close(code.conj().T @ middle @ code, 2*np.eye(2)/3)
    full = np.pi/2
    all_payments = [(bank[:, 1], 0, 1, full), (bank[:, 2], 0, 2, full),
                    (bank[:, 3], 1, 1, full)]
    idle, returned_high, effect = loan(code, 2, all_payments)
    pplus = (plus @ effect @ plus).real
    pminus = (minus @ effect @ minus).real
    pbell = np.trace(effect).real/2
    close([pplus, pminus, pbell], [1, 2/3, 5/6])
    # Trace formula includes the untouched reference. Conditional and all-opportunity
    # probabilities are different when the latch has really been interrogated.
    original_overlap = abs(np.trace(idle.conj().T @ returned_high)/2)**2
    low_overlap = abs(np.trace(idle.conj().T @ (idle-returned_high))/2)**2
    close([original_overlap/pbell, original_overlap, original_overlap+low_overlap],
          [5/6, 25/36, 13/18])
    mid_minus = middle @ code @ minus / np.sqrt(2/3)
    single = [(mid_minus, 0, 1, np.pi/4), (bank[:, 3], 1, 1, full)]
    _, _, single_effect = loan(code, 1, single)
    _, _, double_effect = loan(code, 2, all_payments[:2])
    close(single_effect, np.eye(2)/3)
    close(double_effect, 2*np.eye(2)/3)
    conditional_bias = (pplus-pminus)/(pplus+pminus)
    close(conditional_bias, 1/5)
    return {
        "quantum_in_units_of_J0": 3,
        "ordered_packages_and_old_parent_before_weak_load": str(ready_fixed),
        "weakly_loaded_unknown_code_per_original_offer": str(ready_bit),
        "maximal_real_stroke_given_plus_minus_Bell": ["1", "2/3", "5/6"],
        "Bell_real_stroke_per_original_offer": str(ready_bit*Fraction(5, 6)),
        "after_shape_only_read_and_refund": {
            "Bell_overlap_given_success": "5/6",
            "both_shape_and_original_Bell_per_loaded_offer": "25/36",
            "unconditional_original_Bell_when_shape_bit_is_retained": "13/18",
            "coherently_reversed_without_a_retained_shape_bit": "1"
        },
        "sharp_input_independent_logical_loan_probabilities_by_number_of_raised_modes":
            {"1": "1/3", "2": "2/3"},
        "mean_of_signed_clock_tag_on_latched_subset_in_balanced_example": "1/5",
        "independent_fixed_word_source_can_prefund_one_quantum_given_ready": "5/6",
        "additional_prefunded_source_and_loaded_unknown_code_per_independent_pair":
            str(ready_bit*ready_fixed*Fraction(5, 6)),
        "scope": "ideal resonances; probabilities omit building and reading a spatial strain profile and two clocks"
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(run(), indent=2)+"\n").encode()
    output = HERE / "independent_results.json"
    if args.check:
        if payload != output.read_bytes():
            raise SystemExit("independent_results.json differs")
    else:
        output.write_bytes(payload)
    print(sha256(payload).hexdigest()[:12])
