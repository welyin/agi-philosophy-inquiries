"""Four active addresses of the fixed-composition inventories in rounds 2521/2527."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import numpy as np


def first_batch():
    """Invert the exact joint factorial moments at (N_i,N_f)=(3,1)."""
    size = 1057
    counts_i = (302, 32, 32, 302)
    counts_f = (604, 1, 1, 604)
    prob = Fraction(0)
    for order in range(3, min(counts_i) + 1):
        denom = math.perm(size, order + 1)
        moment = Fraction(denom, math.factorial(order))
        for count_i, count_f in zip(counts_i, counts_f):
            moment *= Fraction(math.perm(count_i, order) * count_f, denom)
        prob += (-1) ** (order - 3) * math.comb(order, 3) * moment
    return prob


def joint_channel(state, unitaries):
    output = np.zeros_like(state)
    for op in unitaries:
        wide = np.kron(op, np.eye(4))
        output += wide @ state @ wide.conj().T / len(unitaries)
    return output


def ent(state):
    values = np.linalg.eigvalsh(state)
    return -sum(float(x) * math.log(float(x)) for x in values if x > 1e-13)


def correlation(state):
    tensor = state.reshape(6, 4, 6, 4)
    return ent(np.trace(tensor, axis1=1, axis2=3)) + ent(
        np.trace(tensor, axis1=0, axis2=2)
    ) - ent(state)


def calculate():
    covers = [sum(1 << j for j in pair) for pair in combinations(range(4), 2)]
    old = [1 << j for j in range(4)]
    amp = np.array([[(-1j) ** ((s ^ f).bit_count()) / 4 for f in old] for s in covers])
    sector = amp @ amp.conj().T
    first = float(np.trace(sector).real / 4)
    joint_vector = amp.reshape(-1) / math.sqrt(4 * first)
    joint = np.outer(joint_vector, joint_vector.conj())
    material = sector / (4 * first)
    phase = lambda mask: np.diag([(-1) ** ((s & mask).bit_count()) for s in covers])
    z = phase(1)
    actual = float(np.trace(sector @ material).real)
    after = (material + z @ material @ z) / 2
    reverse = float(np.trace(sector @ after).real)
    assert np.allclose(after, np.eye(6) / 6)
    assert np.allclose(np.linalg.eigvalsh(sector), [0] * 3 + [.5] * 3)
    one_bit = joint_channel(joint, [np.eye(6), z])
    # Cycle the first three whole active addresses, leave the fourth in place.
    def permute(s):
        return ((s << 1) & 6) | ((s >> 2) & 1) | (s & 8)
    cycle = np.zeros((6, 6))
    for j, s in enumerate(covers):
        cycle[covers.index(permute(s)), j] = 1
    schedules = [np.linalg.matrix_power(cycle, k) @ phase(mask)
                 for k, mask in product(range(3), range(8))]
    full = joint_channel(joint, schedules)
    old_r = np.trace(joint.reshape(6, 4, 6, 4), axis1=0, axis2=2)
    assert np.allclose(full, np.kron(np.eye(6) / 6, old_r))
    # This branch's Choi input is maximally entangled on the three-dimensional support.
    assert np.allclose(np.linalg.eigvalsh(old_r), [0, 1/3, 1/3, 1/3])
    assert abs(correlation(one_bit) - 2 * math.log(3)) < 1e-12
    assert abs(actual - .5) < 1e-12 and abs(reverse - .25) < 1e-12
    prob = first_batch()
    assert 0 < prob < 1
    return {
        "conditional_on_four_active_one_initial_f": {
            "forward_t2": first, "reverse_reusing_raw_t2": actual,
            "reverse_using_random_one_site_phase": reverse,
            "forward_over_uniform_reverse": first / reverse,
            "forward_over_raw_reversal": first / actual,
            "energy_and_axial_readout": "T=+1, delta_A=kappa",
            "surviving_spin_subspace_dimension": 3,
            "posterior_old_partner_mutual_information_nats":
                {"before_screen": correlation(joint), "one_fair_mask": correlation(one_bit),
                 "all_24_schedules": correlation(full)},
            "private_random_isometry_branch_lower_bound_to_fully_decorrelate": 18,
            "paid_phase_and_permutation_schedules_sufficient": len(schedules)},
        "per_fresh_original_1057_address_stock": {
            "four_active_and_one_f": float(prob),
            "first_t2_inside_panel": float(prob * Fraction(3, 8)),
            "first_t2_then_return_raw": float(prob * Fraction(3, 16)),
            "first_t2_then_return_uniform_reverse": float(prob * Fraction(3, 32))}}


def canonical(x):
    if isinstance(x, float):
        return float(format(x, ".11g")) if abs(x) > 1e-13 else 0.0
    if isinstance(x, dict):
        return {k: canonical(v) for k, v in x.items()}
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(canonical(calculate()), indent=2, sort_keys=True) + "\n").encode()
    output_file = Path(__file__).with_name("independent_results.json")
    if args.check:
        if output_file.read_bytes() != raw:
            raise SystemExit("stored results differ")
    else:
        output_file.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
