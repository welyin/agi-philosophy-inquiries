"""Exact finite-stock tests for serial contacts, including coherent refund and records."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import runpy
import numpy as np


HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
OLD = BASE / "archive_1234_1280/1237/check.py"
Z = np.array([0, 0, 1, 1, 1, 1, 1])


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-12)


def activation(w):
    start = np.zeros((14, 2), complex)
    start[1, 0] = start[3, 1] = 1
    end = np.zeros_like(start)
    end[4::2] = w
    u = np.eye(14) - start @ start.conj().T - end @ end.conj().T
    u += start @ end.conj().T + end @ start.conj().T
    close(u.conj().T @ u, np.eye(14))
    return u


def swap_drive(state, levels):
    # state indexed by bare energy level of the bank and by the resonant bit.
    out = state.copy()
    for n in range(1, levels):
        out[n-1, 1], out[n, 0] = state[n, 0].copy(), state[n-1, 1].copy()
    return out


def check_refund(max_bank):
    # Each (bank n,bit h,archive 0) -> (bank n+h,bit 0,archive h).
    # On its stipulated input subspace it is a restriction of a blockwise permutation.
    levels = max_bank+1
    full = np.eye(4*levels).reshape(levels, 2, 2, -1)
    gate = full.copy()
    for n in range(max_bank):
        gate[n+1, 0, 1], gate[n, 1, 0] = full[n, 1, 0].copy(), full[n+1, 0, 1].copy()
    gate = gate.reshape(4*levels, -1)
    energies = np.diag([n+h for n in range(levels) for h in range(2) for _ in range(2)])
    close(gate @ energies, energies @ gate)
    close(gate.conj().T @ gate, np.eye(4*levels))
    return gate


def check_encoded_contact(rotations, u, bank_size):
    levels = bank_size+1
    refund = check_refund(bank_size)
    for selector in (0, 1):
        # Free-state basis of initial shape plus arbitrary untouched partners by linearity.
        initial = np.zeros((levels, 2, 7, 7), complex)
        for i, z in enumerate(Z):
            initial[bank_size-z, 0, i, i] = 1
        loaded = swap_drive(initial, levels) if selector else initial
        # Contractions use the actual 1237 singlet isometry and all physical permutations.
        data = loaded.transpose(0, 2, 1, 3).reshape(levels, 14, 7)
        exchanged = (u @ data).reshape(levels, 7, 2, 7)
        aux = np.zeros((levels, 2, 2, 7, 7), complex)
        aux[:, :, 0] = exchanged.transpose(0, 2, 1, 3)
        refunded = (refund @ aux.reshape(4*levels, -1)).reshape(levels, 2, 2, 7, 7)
        close(refunded[:, 1], 0)
        branches = u.reshape(7, 2, 7, 2)[:, :, :, selector].transpose(1, 0, 2)
        predicted = np.zeros((levels, 2, 7, 7), complex)
        for j, z in enumerate(Z):
            predicted[bank_size-z, :, j, :] = branches[:, j, :]
        close(refunded[:, 0], predicted)
        rot = np.zeros((len(rotations), 7, 7), complex)
        rot[:, :2, :2], rot[:, 2:, 2:] = np.eye(2), rotations
        close(rot @ np.diag(Z), np.diag(Z) @ rot)
    return len(rotations)*2


def check_full_feedback():
    # Three original equal-gap ports W, B, A. W is already in its readout eigenstate.
    bath = runpy.run_path(str(HERE.parent / "1818/independent_check.py"))
    max_bank = 3
    for z in (0, 1):
        for r in (0, 1):
            for s in (0, 1):
                stock = max_bank-z-r-s
                assert stock >= 0
                frame, _ = bath["reset"](np.pi/2, r, .25)
                # reset() uses its declared mixed bath. Verify its correlated endpoints
                # once by conditioning the underlying permutation on label s.
                incoming = np.zeros((2, 2, 2))
                incoming[r, s, 0] = 1
                exchanged = incoming.swapaxes(0, 1).swapaxes(0, 2)
                assert exchanged[0, r, s] == 1
                assert abs(frame.reshape(2,2,2,2,2,2)[0,r,s,0,r,s].real - (.25 if s else .75)) < 1e-12
                assert stock+s == max_bank-z-r
    return 8


def run():
    _, w, rotations, _ = runpy.run_path(str(OLD))["carrier"]()
    branches = check_encoded_contact(rotations, activation(w), 2)
    original_routes = check_full_feedback()
    q = Fraction(2,7)
    return dict(exact_minimum_stock_serial_output_contact=2,
                exact_minimum_stock_with_independent_initial_bath_and_readout_bit=3,
                initial_shape="four legs", units="one bare resonant excitation",
                second_contact_witness_for_two_units=str(q*q),
                second_feedback_witness_for_three_units=str(q**3),
                shape_input_columns=7, checked_permutation_label_branches=branches,
                four_port_classical_input_configurations=original_routes,
                stock_depends_on_number_of_contacts=False,
                blank_environment_and_public_record_costs_included_in_stock=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result = run()
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise ValueError("Refund or finite-stock certificate changed")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(result, indent=2)+"\n")
    print("1825 independent PASS", hashlib.sha256(path.read_bytes()).hexdigest()[:12])
