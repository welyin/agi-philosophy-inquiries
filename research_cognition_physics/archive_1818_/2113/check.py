"""What remains of two finite spin references after a real YY trigger."""
import argparse
import hashlib
import importlib.util
import itertools
import json
from fractions import Fraction as F
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I3 = np.eye(3)


def projector(v):
    return np.outer(v, v.conj())


def angular_sectors():
    rotations = []
    for i in range(3):
        generator = np.zeros((3, 3), dtype=complex)
        a, b = (i + 1) % 3, (i + 2) % 3
        generator[a, b], generator[b, a] = -1j, 1j
        rotations.append(generator)
    pair_square = np.zeros((9, 9), complex)
    all_square = np.zeros((27, 27), complex)
    for j in rotations:
        pair = np.kron(j, I3) + np.kron(I3, j)
        total = np.kron(pair, I3) + np.kron(np.eye(9), j)
        pair_square += pair @ pair
        all_square += total @ total

    def sectors(square, maximum):
        values, vectors = np.linalg.eigh(square)
        return [vectors[:, np.isclose(values, s*(s+1))] @
                vectors[:, np.isclose(values, s*(s+1))].conj().T for s in range(maximum+1)]

    return sectors(pair_square, 2), sectors(all_square, 3)


def rebuilding_gate(pair, all_three):
    identity = np.eye(27)
    swap_sum = np.zeros((27, 27))
    basis = np.eye(27).reshape(3, 3, 3, 27)
    for permutation in itertools.permutations(range(3)):
        swap_sum += basis.transpose((*permutation, 3)).reshape(27, 27)
    sym = swap_sum / 6
    old_line = all_three[1] @ np.kron(pair[2], I3)
    new_line = all_three[1] @ sym
    assert np.allclose(old_line @ new_line @ old_line, 4/9 * old_line)
    # A real, rotation-scalar Hamiltonian on the three labelled bodies.
    h = old_line + new_line - all_three[1]
    eig, vec = np.linalg.eigh(h)
    move = (vec*np.exp(-1j*3*np.pi*eig/4)) @ vec.conj().T
    phase = identity + (1j - 1)*all_three[1]
    gate = (all_three[1] + 2/3*all_three[3]) @ phase @ move
    assert np.linalg.eigvalsh(identity-gate.conj().T @ gate).min() > -1e-10
    return gate


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    spec = importlib.util.spec_from_file_location("old_trigger", HERE/cfg["parent_instrument"])
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    unitary, click = old.pulse_and_reader()
    pair, total = angular_sectors()
    gate = rebuilding_gate(pair, total)
    G = I3.flatten()/sqrt(3)
    assert np.allclose(pair[0], projector(G))
    for n in [I3[1], np.array([2., -1., 3.])/sqrt(14)]:
        t = np.cross(n, I3[0])
        t /= np.linalg.norm(t)
        sn = np.r_[0, n]
        st = np.r_[0, t]
        s = np.eye(4)[0]
        nn = np.kron(n, n)
        q = sqrt(3/2)*(nn-G/sqrt(3))
        assert np.allclose(pair[2] @ q, q)
        rejected = np.eye(36)-click.T @ click
        for bright in (s, sn, (s+1j*sn)/sqrt(2)):
            start = np.kron(bright, nn)
            assert np.allclose(click @ unitary @ start, bright/sqrt(3))
            assert np.allclose(rejected @ unitary @ start, sqrt(2/3)*np.kron(bright, q))
        dark = np.kron(st, nn)
        leftover = rejected @ unitary @ dark
        assert np.allclose(leftover, np.kron(sn, np.kron(n, t)))
        assert np.allclose(unitary.T @ leftover, dark)
        for v, weights in [(n, [0, 2/5, 0, 3/5]), (t, [0, 1/10, 1/2, 2/5])]:
            incoming = np.kron(q, v)
            assert np.allclose([np.vdot(incoming, p @ incoming) for p in total], weights)
        local = q.reshape(3,3) @ q.reshape(3,3).T
        assert np.allclose(local, I3/6 + projector(n)/2)
        for v, weights in [(n,[2/9,1/6,11/18]),(t,[1/18,5/12,19/36])]:
            single_receiver = np.kron(local,projector(v))
            assert np.allclose([np.trace(p @ single_receiver) for p in pair], weights)
        assert np.allclose(gate @ np.kron(q, n), sqrt(2/3)*np.kron(nn, n))
        assert np.allclose(np.vdot(np.kron(nn,n),total[1] @ np.kron(nn,n)),3/5)

    budgets = json.loads((HERE/cfg["source_fractions"]).read_bytes())
    retry = {str(k): str(F(3,5)*(1-F(4,9)**k)) for k in cfg["attempt_limits"]}
    paid = {}
    for basis in ("fixed_kinetic_offsets", "enabled_two_packet_kinetic_exchange"):
        p = F(budgets[basis]["kinetic_high_count_0_1_2_from_two_meters"][2])
        paid[basis] = str(p*F(retry["2"]))
    return {"first_bright_flags":["1/3","2/3"],
            "spin_J_1_2_3_after_rejection":{"parallel":["2/5","0","3/5"],
                                            "perpendicular":["1/10","1/2","2/5"]},
            "ROC_corners_false_then_true":[["0","0"],["1/10","2/5"],["1/2","1"],["1","1"]],
            "optimal_equal_prior_error":{"first_click":"1/2","first_rejection":"1/4",
                                        "only_one_body_after_rejection":"3/8","all_pieces":"1/3"},
            "restoration_conditional_probability":"2/3", "reset_and_retry_per_trial":"4/9",
            "first_delivery_by_attempt_on_certified_bright":retry,"finite_protocol_limit":"3/5",
            "paid_first_delivery_by_attempt_two_given_third_program_ready":paid}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True)+"\n").encode()
    target = HERE/"results.json"
    if args.check:
        assert target.read_bytes() == raw, "stored results differ"
    else:
        target.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])
