"""Check the finite material, quantum address decisions, and partner return."""
import argparse
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
OMEGA = np.exp(2j * np.pi / 3)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=0)


def projector(vector):
    return np.outer(vector, vector.conj())


def material():
    previous = runpy.run_path(str(HERE.parent / "2030/independent_check.py"))
    older = HERE.parent / "2006"
    build = runpy.run_path(str(older / "check.py"))["build_contact"]
    contact = build(json.loads((older / "inputs.json").read_bytes()))
    gates = [previous["addressed_contact"](contact, pos)
             for pos in ((0, 1, 2), (0, 3, 4))]
    active = [(1, 0, 0, 1, 1), (1, 1, 1, 0, 0), (0, 1, 1, 1, 1)]
    columns = np.eye(32)[:, [previous["WORDS"].index(word) for word in active]]
    cycle = columns.T @ gates[1] @ gates[0] @ columns
    close(cycle @ cycle @ cycle, np.eye(3))
    inverse = [np.linalg.matrix_power(cycle.conj().T, j) for j in range(3)]
    bell_outputs = np.column_stack([u.ravel()/np.sqrt(3) for u in inverse])
    close(bell_outputs.conj().T @ bell_outputs, np.eye(3))
    ready = previous["ticket"]()
    close(float(ready), 3/8)
    return cycle, ready, contact


def payment_table(cycle, contact):
    # C_source,A1,B1,A2,B2,A3,B3 followed by two neutral relays and a work cell.
    words = list(product((0, 1), repeat=3))
    def apply_to_word(word, sites):
        src = words.index(tuple(word[i] for i in sites))
        dst = int(np.argmax(abs(contact[:, src])))
        close(abs(contact[dst, src]), 1)
        result = list(word)
        for i, bit in zip(sites, words[dst]):
            result[i] = bit
        return tuple(result)
    source = [(1, 0, 0, 1, 1), (1, 1, 1, 0, 0), (0, 1, 1, 1, 1)]
    ordered = [source[int(np.argmax(abs(np.linalg.matrix_power(cycle, j)[:, 2])))]
               for j in range(3)]
    split = [apply_to_word(word+(1, 1, 1, 1, 1), (0, 5, 6)) for word in ordered]
    ports = [next(i for i in range(3) if word[1+2*i:3+2*i] == (0, 0))
             for word in split]
    paid = np.empty((3, 3), dtype=int)
    for j, word in enumerate(split):
        for guess, port in enumerate(ports):
            final = list(word)
            for left, right in ((1+2*port, 7), (7, 8), (8, 9)):
                final[left], final[right] = final[right], final[left]
            paid[j, guess] = int(final[9] == 0)
            assert final[7:9] == [1, 1]
            assert sum(final[i] == 0 for i in (0, 1, 3, 5, 7, 8, 9)) == 1
            assert sum(final[i] == 0 for i in (0, 2, 4, 6)) == 1
    close(paid, np.eye(3))
    return paid


def tag(j):
    return np.array([1, OMEGA**j]) / np.sqrt(2)


def tag_menu(m):
    states = []
    for j in range(3):
        vector = np.ones(1, complex)
        for _ in range(m):
            vector = np.kron(vector, tag(j))
        states.append(vector)
    groups = np.array([i.bit_count() % 3 for i in range(2**m)])
    weights = np.bincount(groups, minlength=3) / 2**m
    basis = []
    labels = np.flatnonzero(weights)
    for label in labels:
        v = (groups == label).astype(float)
        basis.append(v / np.linalg.norm(v))
    basis = np.column_stack(basis)
    root = np.sqrt(weights[labels])
    dual = np.diag(root * sum(root) / 3)
    effects = []
    usd = []
    for j, state in enumerate(states):
        phase = OMEGA**(j*labels)
        close(basis @ (root * phase), state)
        gap = dual - projector(root*phase) / 3
        assert np.linalg.eigvalsh(gap)[0] >= -1e-12
        close(gap @ phase, 0)
        effects.append(projector(basis @ phase) / 3)
        reciprocal = basis @ (phase / root)
        usd.append(projector(reciprocal) * min(weights) / 3)
    close(sum(effects), basis @ basis.T)
    assert np.linalg.eigvalsh(np.eye(2**m) - sum(usd))[0] >= -1e-12
    def likelihood(povm):
        return np.array([[np.vdot(s, e @ s).real for e in povm] for s in states])
    guess = likelihood(effects)
    exact = likelihood(usd)
    correct = np.trace(guess)/3
    close(np.trace(dual), correct)
    close(guess, np.eye(3)*correct + (1-np.eye(3))*(1-correct)/2)
    close(exact, np.eye(3)*3*min(weights))
    return guess, float(exact[0, 0]), weights


def material_trial(cycle, guess, paid_at):
    # The service word and the independently paid port share only their address.
    bell = np.eye(3).ravel()/np.sqrt(3)
    late = timely = 0.0
    for j in range(3):
        for read in range(3):
            paid = paid_at[j, read]
            for informed in (False, True):
                chosen = (read+1) % 3 if informed and not paid else read
                residual = np.linalg.matrix_power(cycle, (j-chosen) % 3)
                state = np.kron(residual, np.eye(3)) @ bell
                fidelity = abs(np.vdot(bell, state))**2
                probability = guess[j, read] / 3
                if informed:
                    timely += probability * fidelity
                else:
                    late += probability * fidelity
    return late, timely


def hidden_labels():
    joint = []
    for j in range(3):
        joint.append(sum(projector(np.kron(tag(k), tag((j-k) % 3)))
                         for k in range(3))/3)
    close(sum(joint)/3, np.eye(4)/4)
    even = [0, 3]
    for j, rho in enumerate(joint):
        four = rho.reshape(2, 2, 2, 2)
        close(np.trace(four, axis1=0, axis2=2), np.eye(2)/2)
        close(np.trace(four, axis1=1, axis2=3), np.eye(2)/2)
        close(rho[np.ix_(even, even)], projector(tag(j))/2)
        close(rho[np.ix_([1, 2], [1, 2])], np.eye(2)/4)
        close(rho[np.ix_(even, [1, 2])], 0)
    return {"one_program_success_both": "1/3",
            "joint_program_success_correlated_or_scrambled": ["1/2", "1/3"],
            "mean_density_in_both": "I4/4",
            "equal_absolute_error_below_for_disjoint_centres": "1/12"}


def calculate():
    cycle, ready, contact = material()
    paid_at = payment_table(cycle, contact)
    rows = []
    for m in range(3):
        guess, exact, weights = tag_menu(m)
        p = np.trace(guess)/3
        late, timely = material_trial(cycle, guess, paid_at)
        close(late, p)
        close(timely, (1+p)/2)
        if m:
            close(p, (2/3, (1.5+np.sqrt(2))/3)[m-1])
        rows.append({"copies_at_decision": m,
                     "residue_probabilities": [str(Fraction(v)) for v in weights],
                     "full_denominator_pay_or_blind_partner_return": round(p, 12),
                     "unambiguous_fraction_before_port_receipt": round(exact, 12),
                     "return_if_receipt_in_time_at_max_payment": round(timely, 12),
                     "per_ready_root_mean_paid_quanta_given_other_material": round(float(ready)*p, 12),
                     "per_ready_root_unambiguous_given_other_material": round(float(ready)*exact, 12)})
    return {"address_ready": str(ready), "paid_from_registered_word": paid_at.tolist(),
            "quantum_programs": rows,
            "hidden_shared_label": hidden_labels()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    encoded = (json.dumps(calculate(), indent=2)+"\n").encode("utf-8")
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes() != encoded:
            raise SystemExit("2031 independent results differ")
    else:
        path.write_bytes(encoded)
    print("2031 independent", hashlib.sha256(encoded).hexdigest()[:12])
