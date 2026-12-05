"""Rebuild two addressed lineage contacts and distinguish three equilibration tasks."""
import argparse
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
WORDS = list(product((0, 1), repeat=5))  # + sign is bit 0


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-11)


def addressed_contact(matrix, positions):
    out = np.zeros((32, 32), complex)
    triples = list(product((0, 1), repeat=3))
    for col, word in enumerate(WORDS):
        source = triples.index(tuple(word[pos] for pos in positions))
        for row, target in enumerate(triples):
            dest = list(word)
            for pos, bit in zip(positions, target):
                dest[pos] = bit
            out[WORDS.index(tuple(dest)), col] = matrix[row, source]
    close(out.conj().T @ out, np.eye(32))
    return out


def ticket():
    old = runpy.run_path(str(HERE.parent / "2009/independent_check.py"))
    for sign in (0, 1):
        prepared, _, _ = old["prepared_leaf_pairs"](sign)
        block = old["block"](prepared, 1)
        close(block @ block.conj().T, np.eye(3)/8)
    return Fraction(3, 8)


def choi(unitaries):
    vectors = [u.reshape(-1) / np.sqrt(3) for u in unitaries]
    return sum(np.outer(v, v.conj()) for v in vectors) / len(vectors)


def calculate():
    root = HERE.parent / "2006"
    old = runpy.run_path(str(root / "check.py"))
    contact = old["build_contact"](json.loads((root/"inputs.json").read_bytes()))
    gates = [addressed_contact(contact, pos) for pos in [(0, 1, 2), (0, 3, 4)]]
    # One C-or-A excitation and one C-or-B excitation, in the old signed units.
    shell = [w for w in WORDS if w[0]+w[1]+w[3] == w[0]+w[2]+w[4] == 2]
    active = [(1,0,0,1,1), (1,1,1,0,0), (0,1,1,1,1)]
    dark = [w for w in shell if w not in active]
    assert len(dark) == 2
    basis = np.eye(32)[:, [WORDS.index(w) for w in active+dark]]
    for gate, perm in zip(gates, [[2,1,0,3,4], [0,2,1,3,4]]):
        close(gate @ basis, basis[:, perm])
    cycle = (basis.conj().T @ gates[1] @ gates[0] @ basis)[:3,:3]
    powers = [np.linalg.matrix_power(cycle, j) for j in range(3)]
    close(cycle @ powers[2], np.eye(3))
    for proj in np.eye(3):
        effect = np.diag(proj)
        close(sum(u.conj().T @ effect @ u for u in powers)/3, np.eye(3)/3)
    full_powers = [np.linalg.matrix_power(gates[1] @ gates[0],j) for j in range(3)]
    effect = np.diag([float(w[0] == 0) for w in WORDS])
    equalized = sum(basis.conj().T @ u.conj().T @ effect @ u @ basis for u in full_powers)/3
    close(equalized, np.diag([1/3]*3+[0]*2))
    q = ticket()
    omega = np.exp(2j*np.pi/3)
    # Local occupation phases on A1,A2; use only if independent timed controls are allowed.
    phase = np.diag([omega**(int(w[1]==0)+2*int(w[3]==0)) for w in active])
    close(phase, np.diag([omega,omega**2,1]))
    all_controls = [u @ np.linalg.matrix_power(phase,k) for u in powers for k in range(3)]
    coarse, full = choi(powers), choi(all_controls)
    close(full, np.eye(9)/9)
    close(np.linalg.eigvalsh(coarse), [0]*6+[1/3]*3)
    distance = np.abs(np.linalg.eigvalsh(coarse-full)).sum()/2
    close(distance, 2/3)
    bell = np.eye(3).reshape(-1)/np.sqrt(3)
    def overlap(matrix):
        return np.vdot(bell, matrix @ bell).real
    close(overlap(coarse), 1/3)
    close(overlap(full), 1/9)
    for depth in (1,2,3):
        reused = [np.linalg.matrix_power(u,depth) for u in powers]
        fresh = [np.linalg.matrix_power(cycle,sum(keys)) for keys in product(range(3), repeat=depth)]
        close(choi(fresh), coarse)
        close(choi(reused), coarse if depth < 3 else choi([np.eye(3)]))
    start = np.eye(3)[:, 2]
    positive = np.outer(start, start)
    def twice_positive(first, second):
        branch = positive @ second @ positive @ first @ start
        return np.vdot(branch, branch).real
    close(sum(twice_positive(u,u) for u in powers)/3, 1/3)
    close(sum(twice_positive(u,v) for u,v in product(powers,repeat=2))/9, 1/9)
    return {
        "basis_plus_is_bit_zero":active+dark,
        "one_material_ticket_three_ready_root_branches_each":str(q/3),
        "C_positive_on_connected_sector":"1/3",
        "C_positive_on_full_uniform_shell":"1/5",
        "classical_command_largest_weight_for_species_and_full_reset":["1/3","1/9"],
        "rank_on_material_and_original_partner":[3,9],
        "trace_distance_from_full_reset":"2/3",
        "Bell_return_after_three_steps_same_ticket_or_fresh":["1","1/3"],
        "first_two_both_C_positive_from_positive_with_intermediate_read":["1/3","1/9"],
        "raw_all_tickets_ready_for_one_two_three_independent_roots":[str(q**j) for j in (1,2,3)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2)+"\n").encode("utf8")
    target = HERE/"independent_results.json"
    if args.check:
        if target.read_bytes() != data:
            raise SystemExit("2030 independent result changed")
    else:
        target.write_bytes(data)
    print("2030 independent", hashlib.sha256(data).hexdigest()[:12])
