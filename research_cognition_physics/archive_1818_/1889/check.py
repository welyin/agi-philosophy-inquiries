"""Returned physical singlet, recursive heat pulse and two independent successors."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def assert_close(left, right):
    np.testing.assert_allclose(left, right, rtol=1e-11, atol=1e-11)


def factor_swap(dim):
    return np.eye(dim**2).reshape([dim]*4).swapaxes(0, 1).reshape(dim**2, dim**2)


def actual_colour_maps(dim):
    # Input sites A,B,T; the neutral-pair column/row is not the thermal SWAP.
    omega = np.eye(dim).reshape(-1, 1) / math.sqrt(dim)
    load = np.kron(np.eye(dim), omega)
    returned = np.einsum("at,bj->abtj", omega.reshape(dim, dim),
                         np.eye(dim)).reshape(dim**3, dim)
    colour_swap = np.kron(factor_swap(dim), np.eye(dim))
    assert_close(returned.conj().T @ load, np.eye(dim) / dim)
    assert_close(returned.conj().T @ colour_swap @ load, np.eye(dim))
    return load, returned, colour_swap


def relay(dim, theta, steps, cold, hot):
    load, returned, colour_swap = actual_colour_maps(dim)
    energy_swap = factor_swap(2)
    pulse = (math.cos(theta) * np.eye(4 * dim**3)
             - 1j * math.sin(theta) * np.kron(energy_swap, colour_swap))
    after = np.kron(np.eye(4), returned.conj().T) @ pulse @ np.kron(np.eye(4), load)
    contracted = math.cos(theta) * np.eye(4) / dim - 1j * math.sin(theta) * energy_swap
    assert_close(after, np.kron(contracted, np.eye(dim)))
    prob = math.sin(theta)**2 + math.cos(theta)**2 / dim**2
    assert_close(after.conj().T @ after, prob*np.eye(4*dim))
    energy_unitary = contracted / math.sqrt(prob)
    assert_close(energy_unitary.conj().T @ energy_unitary, np.eye(4))
    diag_initial = np.kron([1-cold, cold], [1-hot, hot])
    marked = np.abs(energy_unitary)**2
    data = {}
    for step in steps:
        coherent = np.linalg.matrix_power(energy_unitary, step)
        logged = np.linalg.matrix_power(marked, step)
        coherent_change = abs(coherent[2, 1])**2
        recorded_change = logged[2, 1]
        assert_close(coherent_change, math.sin(step*math.atan2(
            math.sin(theta), math.cos(theta)/dim))**2)
        cold_after = float((np.abs(coherent)**2 @ diag_initial)[2:].sum())
        cold_logged = float((logged @ diag_initial)[2:].sum())
        data[str(step)] = {
            "success": prob**step, "conditioned_energy_flip_01_no_log": coherent_change,
            "conditioned_energy_flip_01_with_log": recorded_change,
            "conditioned_cold_high_no_log": cold_after,
            "conditioned_cold_high_with_log": cold_logged}
    return prob, data


def slot_permutation(dim, order):
    basis = np.eye(dim**3).reshape(dim, dim, dim, -1)
    return basis.transpose(*order, 3).reshape(dim**3, dim**3)


def joint_test(dim):
    identity = np.eye(dim**3)
    f12 = slot_permutation(dim, (1, 0, 2))
    f23 = slot_permutation(dim, (0, 2, 1))
    f13 = slot_permutation(dim, (2, 1, 0))
    cycle = f12 @ f23
    mixed = (2*identity - cycle - cycle.T)/3
    symmetric = sum(slot_permutation(dim, perm)
                    for perm in itertools.permutations(range(3))) / 6
    antisymmetric = identity - mixed - symmetric
    for proj in (mixed, symmetric, antisymmetric):
        assert_close(proj @ proj, proj)
        assert_close(proj.T, proj)
    dims = [int(round(np.trace(p))) for p in (symmetric, mixed, antisymmetric)]
    assert dims == [10, 16, 1]
    # An S3 multiplicity qubit with eight spectator carrier components.
    zmat = mixed @ f12
    xmat = mixed @ (f23 - f13)/math.sqrt(3)
    assert_close(zmat @ zmat, mixed)
    assert_close(xmat @ xmat, mixed)
    assert_close(xmat @ zmat + zmat @ xmat, 0)
    anc_dim = dim**3
    phi = np.eye(anc_dim).reshape(-1)/math.sqrt(anc_dim)
    event = (mixed @ phi.reshape(anc_dim, anc_dim) @ mixed.T).reshape(-1)
    pcode = np.vdot(event, event).real
    event /= math.sqrt(pcode)
    left = [f12, f23]
    right = [-f13, f12]

    def correlations(state, left_ops, right_ops):
        psi = state.reshape(anc_dim, anc_dim)
        return np.array([[np.vdot(psi, a@psi@b.T).real for b in right_ops]
                         for a in left_ops])

    def chsh(corr):
        return corr[0, 0] + corr[0, 1] + corr[1, 0] - corr[1, 1]

    good = correlations(event, left, right)
    assert_close(good, [[.5, 1], [.5, -.5]])
    all_left = [mixed@op+identity-mixed for op in left]
    all_right = [mixed@op+identity-mixed for op in right]
    full = correlations(phi, all_left, all_right)
    indep = np.outer([np.trace(op)/anc_dim for op in all_left],
                     [np.trace(op)/anc_dim for op in all_right])
    handed = 1j*(cycle-cycle.T)/math.sqrt(3)
    assert_close(handed @ handed, mixed)
    fore = correlations(phi, [handed], [handed])[0, 0]
    reverse = correlations(phi, [handed], [-handed])[0, 0]
    assert_close([fore, reverse], [-pcode, pcode])
    assert_close(chsh(full), 62/27)
    assert_close(chsh(indep), 242/729)
    return {"sector_ranks_symmetric_mixed_alternating": dims,
            "mixed_pair_probability": pcode,
            "conditioned_correlations": good.tolist(),
            "conditioned_chsh": chsh(good), "all_correlations": full.tolist(),
            "all_chsh": chsh(full), "separately_scrambled_pair_all_chsh": chsh(indep),
            "oriented_cycle_correlation_all_same_order_reversed_and_scrambled":
                [fore, reverse, 0],
            "separately_scrambled_mixed_mixed_probability": pcode**2,
            "twice_measured_singlet_return_true_vs_scrambled": [1, 1/dim**2],
            "tolerable_uniform_full_correlator_error_strictly_less_than":
                (chsh(full)-2)/4}


def rounded(value):
    if isinstance(value, dict):
        return {key:rounded(item) for key,item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), 11)
    return value


def compute():
    config = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    cold, hot = [a/b for a,b in [config["cold_high_fraction"],config["hot_high_fraction"]]]
    dim = config["colour_dimension"]
    prob, histories = relay(dim, math.pi*config["exchange_angle_pi_units"],
                            config["transfer_steps"], cold, hot)
    for angle in [0., math.pi/9, math.pi/2]:
        relay(dim, angle, [1, 2], cold, hot)
    joint = joint_test(dim)
    count = config["independently_ready_attempts"]
    k = config["cross_links"]
    enough = sum(math.comb(count,i)*prob**i*(1-prob)**(count-i)
                 for i in range(k,count+1))
    return rounded({"relay": histories, "local_two_successor_test": joint,
                    "fixed_three_input_attempts_usable_bell": prob**k * joint["mixed_pair_probability"],
                    "six_fresh_attempts_at_least_three_pairs": enough,
                    "six_attempts_select_first_three_then_usable_bell": enough * joint["mixed_pair_probability"],
                    "expected_fresh_attempts_for_three_pairs": k/prob})


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    check = args.parse_args().check
    result = compute()
    target = HERE/"results.json"
    if check:
        if result != json.loads(target.read_text(encoding="utf8")):
            raise SystemExit("1889 result mismatch")
        print("1889 main", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
    else:
        target.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
