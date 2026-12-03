"""Spin-preserving fermion transfer paid by the same finite source and triggered by a parent's joint return."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def annihilate(mode):
    mask = 1 << mode
    result = np.zeros((64, 64))
    for state in range(64):
        if state & mask:
            result[state ^ mask, state] = (-1)**((state & (mask-1)).bit_count())
    return result


def pulse(state, transfer):
    # transfer is a partial isometry between disjoint resonant occupation codes.
    # Bank indices are 0 empty, 1 full. Exact pi/2 pulse on each live block.
    initial = transfer.conj().T @ transfer
    final = transfer @ transfer.conj().T
    return np.stack(((np.eye(64)-final) @ state[0] - 1j*transfer @ state[1],
                     (np.eye(64)-initial) @ state[1] - 1j*transfer.conj().T @ state[0]))


def norm2(v):
    return float(np.vdot(v, v).real)


def rounded(x):
    return round(float(x), 10)


def run():
    data = json.loads((HERE/"inputs.json").read_bytes())
    gap = json.loads((HERE/data["source_calibration"]).read_bytes())["stop_gap"]
    contract = json.loads((HERE/data["local_write_contract"]).read_bytes())
    delta = gap*Fraction(*contract["gap_ratio_orbital_over_packet"])
    assert delta == gap/2
    basis = np.eye(64)
    dl = basis[:, 3]
    parent = basis[:, [(1 << a) | (1 << b) for a in (0, 1) for b in (2, 3)]]
    child = basis[:, [(1 << a) | (1 << b) for a in (0, 1) for b in (4, 5)]]
    c = [annihilate(m) for m in range(6)]
    promote = c[2].T @ c[0] + c[3].T @ c[1]
    transfer = c[4].T @ c[2] + c[5].T @ c[3]
    singlet = np.array([0, 1, -1, 0])/math.sqrt(2)
    assert np.allclose(promote @ dl, math.sqrt(2)*parent @ singlet)
    assert np.allclose(transfer @ parent, child)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    keep = (np.eye(4) - np.kron(y, y))/2
    vertex = child @ keep @ parent.conj().T
    first_vertex = np.outer(parent @ singlet, dl)
    bare = (delta * sum(c[i].T @ c[i] for i in (2,3))
            + gap * np.diag([int((s & 15).bit_count() == 1 and (s >> 4).bit_count() == 1)
                             for s in range(64)]))
    number = sum(a.T @ a for a in c)
    for v in (first_vertex, vertex):
        assert np.allclose(bare @ v - v @ bare, delta*v)
        assert np.allclose(number @ v, v @ number)
        assert np.allclose(v @ v, 0)
        assert np.allclose(v @ v.conj().T @ v, v)
    prep = pulse(np.stack([np.zeros(64), dl]), first_vertex)
    assert np.allclose(prep[0], -1j*parent @ singlet) and norm2(prep[1]) < 1e-12
    cnot = np.eye(4)[[0,1,3,2]]
    rev = np.eye(4)[[0,3,2,1]]
    ry = np.array([[1,-1],[1,1]])/math.sqrt(2)
    feedback = cnot @ np.kron(ry, np.eye(2)) @ rev
    two_updates = np.kron(feedback, feedback)
    child_embed = np.zeros((16, 4))
    for spin_a in range(2):
        for spin_b in range(2):
            # Ordered local registers S_A,R_A,S_B,R_B. Each bank is charged at arrival.
            child_embed[8*spin_a+2*spin_b, 2*spin_a+spin_b] = 1
    # A fixed, calibratable spin encoder sends a known promoted singlet to |00>.
    hadamard = np.array([[1, 1], [1, -1]])/math.sqrt(2)
    encoder = np.kron(x @ hadamard, x) @ cnot
    seed = encoder @ singlet
    assert np.isclose(abs(seed[0]), 1)
    rates = {}
    encoded = []
    children_after_two = {}
    for label in (0, 1):
        entry = np.kron(np.eye(2), np.linalg.matrix_power(x, label)) @ seed
        written = feedback @ entry
        assert abs(norm2(keep @ entry) - .5) < 1e-12
        for rotation in (0, math.pi/3, math.pi/2, math.pi):
            phase = np.diag([1, np.exp(1j*rotation)])
            source = parent @ np.kron(np.eye(2), phase) @ written
            empty = np.zeros(64)
            out = pulse(np.stack([empty, source]), vertex)
            split = norm2(out[0])
            assert abs(split - math.cos(rotation/2)**2) < 1e-12
            assert abs(split+norm2(out[1])-1) < 1e-12
            amp = np.exp(.5j*rotation)*math.cos(rotation/2)
            assert np.allclose(child.conj().T @ out[0], -1j*amp*written)
            if rotation == 0:
                encoded.append(written)
                delivered_spins = child.conj().T @ out[0]
                assert np.allclose(delivered_spins, -1j*written)
                ready = child_embed @ delivered_spins
                after_two = two_updates @ two_updates @ ready
                local_read = np.kron(x, x)
                action_x = np.kron(x, np.eye(2))
                probes = (np.kron(local_read, np.eye(4)), np.kron(np.eye(4), local_read),
                          np.kron(action_x, action_x))
                reads = [rounded(np.vdot(after_two, obs @ after_two).real) for obs in probes]
                assert reads == [1.0, 1.0, (-1.0)**label]
                children_after_two[str(label)] = reads
                assert np.allclose(np.linalg.matrix_power(two_updates, 6) @ ready, ready)
            if label == 0:
                rates[str(round(rotation/math.pi, 6))] = rounded(split)
    code = np.column_stack(encoded)
    assert np.allclose(code.conj().T @ code, np.eye(2))
    assert np.allclose(child.conj().T @ vertex @ parent @ code, code)
    inventory = json.loads((HERE/data["occupancy_source"]).read_bytes())
    full = {}
    for name in ("fixed_kinetic_offsets", "enabled_two_packet_kinetic_exchange"):
        two = Fraction(inventory[name]["kinetic_high_count_0_1_2_from_two_meters"][2])
        full[name] = {"enough_for_both_working_children": str(two),
                      "heldout_pi_over_three_split_and_two_ready": str(3*two/4),
                      "heldout_pi_over_two_split_and_two_ready": str(two/2)}
    return {"initial_atoms": 2, "half_packet_gap": delta,
            "ground_pair_to_parent_code_energy": delta, "parent_to_split_energy": gap-delta,
            "two_prepaid_children_return_banks": 2*delta,
            "encoded_dimension_preserved_with_arbitrary_partner": len(encoded),
            "trigger_with_parent_update_bypassed_for_either_seed": 0.5,
            "trigger_prob_by_local_phase_in_pi": rates,
            "actual_parent_to_children_after_two_M_A_M_B_action_XX": children_after_two,
            "original_four_packet_trials": full}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    dest = HERE/"results.json"
    payload = (json.dumps(run(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        if payload != dest.read_bytes():
            raise ValueError("Trigger, cost or logical return changed")
    else:
        dest.write_bytes(payload)
    print("2112 same atoms parent-triggered division", hashlib.sha256(payload).hexdigest()[:12])
