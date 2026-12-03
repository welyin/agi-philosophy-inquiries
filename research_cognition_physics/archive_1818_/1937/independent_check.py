"""Static calorimetric compensation with indistinguishable conditional forward receipts."""
import argparse
import hashlib
import itertools
import json
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STATES = list(itertools.product(range(2), repeat=3))  # RF (balance minus 4), A, B


def pulse(address, probability):
    op = np.eye(len(STATES), dtype=complex)
    for i, initial in enumerate(STATES):
        if initial[0] or not initial[address]:
            continue
        end = list(initial)
        end[0], end[address] = 1, 0
        j = STATES.index(tuple(end))
        op[i, i] = op[j, j] = math.sqrt(1 - probability)
        op[i, j] = op[j, i] = -1j * math.sqrt(probability)
    energy = np.diag([sum(state) for state in STATES])
    assert np.allclose(op.conj().T @ op, np.eye(8))
    assert np.allclose(op @ energy, energy @ op)
    return op


def heat_probability(a, b):
    return (F(2, 7) if a else F(5, 7)) * (F(1, 4) if b else F(3, 4))


def rounded(number):
    return float(f"{float(number):.12g}")


def test(op):
    source = [0., 0.]
    record = {}
    reverse = 0.
    compensation_injected_at_each_site = set()
    for i, state in enumerate(STATES):
        if state[0]:
            continue
        a, b = state[1:]
        initial_weight = heat_probability(a, b)
        joint_rate = 0.
        for j, final in enumerate(STATES):
            probability = float(abs(op[j, i])**2)
            if probability < 1e-14:
                continue
            # One unit of initial reserve per site; an allowed reversible route
            # adds each site's initial-minus-final energy to that site's reserve.
            final_reserves = tuple(1 + x - y for x, y in zip(state, final))
            assert min(final_reserves) >= 0 and max(final_reserves) <= 2
            assert sum(final_reserves) == 3
            assert tuple(x + 1 for x in state) == tuple(y + z for y, z in zip(final, final_reserves))
            compensation_injected_at_each_site.add(tuple(z - 1 for z in final_reserves))
            if final[0] == 1:
                lost = [a - final[1], b - final[2]]
                assert sorted(lost) == [0, 1]
                source[lost.index(1)] += probability * initial_weight
                joint_rate += probability
                reverse += heat_probability(*final[1:]) * abs(op.conj().T[i, j])**2
        record[f"{a}{b}"] = rounded(joint_rate)
    assert np.isclose(reverse, 2.5 * source[0] + 3 * source[1])
    return record, source, reverse, [list(row) for row in sorted(compensation_injected_at_each_site)]


def calculate():
    base = (27 / 64) * (3 - math.sqrt(5)) / 2
    actual_ab = pulse(2, F(1, 2)) @ pulse(1, F(3, 4))
    comparison_ba = pulse(1, F(3, 8)) @ pulse(2, F(4, 5))
    first = test(actual_ab)
    second = test(comparison_ba)
    assert first[0] == second[0] == {"00": 0, "10": .375, "01": .5, "11": .875}
    assert np.allclose(first[1], [float(F(15,112)),float(F(11,112))])
    assert np.allclose(second[1], [float(F(3,35)),float(F(41,280))])
    assert np.isclose(second[2] - first[2], float(F(27,1120)))
    delta_donor = F(27,560)
    assert np.isclose(first[1][0] - second[1][0], float(delta_donor))
    # Free-photon/partner factors multiply each receipt. Use an input field
    # with overlap one with the chosen effect here; no conditioning multiplier.
    output = {"check_1935_base": rounded(base),
              "conditional_forward_given_initial_bits": first[0],
              "both_schedules_forward_per_original_trial": rounded(base * 13/56),
              "reverse_per_original_trial": [rounded(base * first[2]), rounded(base * second[2])],
              "reverse_difference_per_original_trial": rounded(base * F(27,1120)),
              "uncancelled_geometric_difference_per_original_trial_per_unit_kernel_difference":
                  rounded(base * delta_donor),
              "equal_error_halfwidth_per_unit_kernel_difference_at_complete_visibility":
                  rounded(base * delta_donor / 2),
              "reserve_transfer_triplets_RF_A_B_for_each_schedule": [first[3],second[3]]}
    # Synthetic independent affine Newtonian read heads for the same address records.
    for h_a,h_b in [(2., -.5), (.25, 2.5), (0., 0.)]:
        d1 = np.dot(first[1], [h_a, h_b])
        d2 = np.dot(second[1], [h_a, h_b])
        assert np.isclose(d1 - d2, (h_a - h_b) * float(delta_donor))
    return output


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--check", action="store_true")
    options = arg.parse_args()
    data = calculate()
    text = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path = HERE / "independent_results.json"
    if options.check:
        if json.loads(path.read_text(encoding="utf8")) != data:
            raise SystemExit("results do not reproduce")
    else:
        path.write_text(text, encoding="utf8")
    print("1937 independent", hashlib.sha256(text.encode()).hexdigest()[:12])
