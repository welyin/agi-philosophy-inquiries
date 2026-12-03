"""Project the actual six-ticket determinant first; simulate weak-only contacts."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def sign(p):
    inv = sum(x > y for k, x in enumerate(p) for y in p[k + 1:])
    return (-1) ** inv


def post_color():
    spin = np.zeros(64, dtype=complex)
    for tickets in itertools.permutations(range(6)):
        colors = [x // 2 for x in tickets]
        if len(set(colors[:3])) != 3 or len(set(colors[3:])) != 3:
            continue
        word = sum((x % 2) << k for k, x in enumerate(tickets))
        spin[word] += sign(tickets) * sign(colors[:3]) * sign(colors[3:])
    spin /= 6 * math.sqrt(math.factorial(6))
    weight = float(np.vdot(spin, spin).real)
    return weight, spin / math.sqrt(weight)


def swap_index(word, i, j):
    if ((word >> i) ^ (word >> j)) & 1:
        return word ^ (1 << i) ^ (1 << j)
    return word


def swap(i, j):
    order = [swap_index(word, i, j) for word in range(64)]
    return np.eye(64)[order]


def pulse(v, op, theta):
    return math.cos(theta) * v - 1j * math.sin(theta) * (op @ v)


def spin_squared(first, last):
    size = last - first
    base = np.eye(64) * (3 * size - size * (size - 1)) / 4
    for i, j in itertools.combinations(range(first, last), 2):
        base += swap(i, j)
    return base


def expectation(v, op):
    return float(np.vdot(v, op @ v).real)


def calculate():
    color, d = post_color()
    assert abs(color - .2) < 1e-13
    identity = np.eye(64)
    p, q = swap(0, 3), swap(0, 4)
    a2, b2, total = (spin_squared(*interval) for interval in [(0, 3), (3, 6), (0, 6)])
    half_a, half_b = (3.75 * identity - a2) / 3, (3.75 * identity - b2) / 3
    both = half_a @ half_b
    assert np.linalg.norm(total @ d) < 1e-13
    assert np.linalg.norm(both @ d) < 1e-13
    assert abs(expectation(d, q @ p) + 1/3) < 1e-13
    single = pulse(d, p, math.pi/2)
    x, y = math.pi/3, 2*math.pi/3
    out = pulse(pulse(d, p, x), q, y)
    mirror = pulse(pulse(d, p, y), q, x)
    assert np.linalg.norm(both @ out - out) < 1e-13
    assert np.linalg.norm(total @ out) < 1e-13
    assert np.linalg.norm(pulse(pulse(out, q, math.pi-y), p, math.pi-x) - d) < 1e-13
    one_wire = pulse(swap(3, 4) @ pulse(d, p, x), p, y)
    assert np.linalg.norm(swap(3, 4) @ one_wire - out) < 1e-13
    pair_ops = {"A23":swap(1, 2), "B45":swap(3, 4),
                "B46":swap(3, 5), "B56":swap(4, 5)}
    r, s = pair_ops["B45"], pair_ops["B56"]
    hand = 1j * (r @ s - s @ r)
    observed = {name: (1 - expectation(out, op))/2 for name, op in pair_ops.items()}
    for name, op in pair_ops.items():
        assert abs(expectation(mirror, op) - expectation(out, op)) < 1e-13
    for a, b in itertools.product([0, .14, x, y, math.pi], repeat=2):
        v = pulse(pulse(d, p, a), q, b)
        survival = (math.cos(a)*math.cos(b) + math.sin(a)*math.sin(b)/3)**2
        survival += math.sin(a+b)**2 / 9
        assert abs(expectation(v, both) - (1-survival)) < 1e-13

    return {
        "color_two_singlets_probability": color, "weak_initial_doublets_probability": expectation(d,both),
        "qualification_per_prepared_six_ticket_determinant":{
            "one_full_cross_weak_swap": color * expectation(single, both),
            "two_positive_partial_cross_swaps": color * expectation(out, both)},
        "angles_over_pi": [1/3, 2/3], "singlet_pair_probability_given_qualification": observed,
        "B_commutator_i_P45P56_minus_P56P45_given_qualification":
            {"original":expectation(out, hand), "complemented_angles":expectation(mirror, hand)},
        "P45_P56_cycle_complex_amplitude":
            [float(np.vdot(out, r@s@out).real), float(np.vdot(out, r@s@out).imag)],
        "example_abs_angle_error_bound_per_gate_rad": .01,
        "conditional_min_total_qualification_at_error": color*(1-(.02)**2),
        "spatial_partner_acts_as_identity_on_all_branches_if_encoded_control_factorizes": True}


def tidy(x):
    if isinstance(x, float):
        return round(x, 11) or 0.0
    if isinstance(x, list):
        return [tidy(v) for v in x]
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(tidy(calculate()), sort_keys=True, indent=2) + "\n").encode()
    dest = Path(__file__).with_name("independent_results.json")
    if args.check:
        if dest.read_bytes() != raw:
            raise SystemExit("stored results differ")
    else:
        dest.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
