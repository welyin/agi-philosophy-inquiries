"""Same-seed material drives a paid physical recoil. Audit the public receipt and recoverability."""
import argparse
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import atan, pi, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def import_local(name, name_in_cfg):
    spec = spec_from_file_location(name, HERE / CFG[name_in_cfg])
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MECH = import_local("ancestral_recoil", "paid_mechanics")
SPIN = import_local("ancestral_singlet", "four_spin_material")
KICKS = MECH.KICKS
WORK_TOP = MECH.THERMAL["work_top"]
RECEIVER_TOP = MECH.THERMAL["radiation_top"]
I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Z = np.diag([1, -1])


def material_and_ports():
    code, (swap12, swap23) = SPIN.material()
    birth_word = MECH.word(2, 0)
    basis_index = sum(bit << (3-step) for step, bit in enumerate(birth_word))
    seed = code.conj().T @ np.eye(16)[:, basis_index]
    assert np.isclose(np.vdot(seed, seed), 1/3)
    seed /= np.linalg.norm(seed)
    p, q = (code.conj().T @ gate @ code for gate in (swap12, swap23))
    assert np.allclose(q @ seed, seed)
    hadamard = np.kron(np.array([[1, 1], [1, -1]])/sqrt(2), I2)
    controlled_swap = np.block([[I2, np.zeros((2, 2))], [np.zeros((2, 2)), q]])
    router = hadamard @ controlled_swap @ hadamard
    projectors = [(I2+q)/2, (I2-q)/2]
    assert np.allclose(router @ router, np.eye(4))
    for port, projector in enumerate(projectors):
        assert np.allclose(router[2*port:2*port+2, :2], projector)
        # Running the router again clears either correctly paired port.
        embedded = np.kron(I2[:, port, None], projector)
        assert np.allclose(router @ embedded, np.kron(I2[:, :1], projector))
    assert np.allclose(hadamard @ np.eye(4) @ hadamard, np.eye(4))
    states = {}
    for label, angle in (("source", 0), ("holdout", CFG["holdout_exchange_angle_in_units_of_pi"]*pi),
                         ("balanced", atan(sqrt(2)))):
        state = SPIN.evolution(p, angle) @ seed
        weights = [float(np.linalg.norm(proj @ state)**2) for proj in projectors]
        states[label] = weights
    assert np.allclose(states["holdout"], [5/8, 3/8])
    assert np.allclose(states["balanced"], [.5, .5])
    return states


def route(root, sector, inventory):
    j, work, receiver = inventory
    rows = []
    for role in MECH.word(1, root):
        matter = MECH.LEVEL["A_parent"]
        k = KICKS[role ^ sector]
        for operation in MECH.THERMAL["routes"][str(role)]:
            before = matter + j*j + work + receiver
            if operation.startswith("pay"):
                next_j = j+k
                work -= MECH.PAY[role] + next_j**2-j**2
                j = next_j
                matter += MECH.PAY[role]
            else:
                receiver += MECH.EMIT[role]
                matter -= MECH.EMIT[role]
            if not (0 <= work <= WORK_TOP and 0 <= receiver <= RECEIVER_TOP):
                return None
            assert before == matter + j*j + work + receiver
        assert matter == MECH.LEVEL["B_daughter"]
        rows.append([k, j, work, receiver])
    return rows


def source_yield():
    stock = MECH.probability(WORK_TOP, MECH.THERMAL["gibbs_ratio_work"])
    receiver = MECH.probability(RECEIVER_TOP, MECH.THERMAL["gibbs_ratio_radiation"])
    raw = MECH.CFG["initial_rotor_weights"]
    total_weight = sum(weight for _, weight in raw)
    guaranteed = 0.
    thresholds = {}
    for j, weight in raw:
        costs = [2*j*k + k*k for k in KICKS]
        total = sum(MECH.PAY) + 2*j*sum(KICKS) + sum(KICKS)**2
        lower = max(0, total, max(MECH.PAY)+max(costs))
        upper = WORK_TOP+min(0, total, min(MECH.PAY)+min(costs))
        thresholds[str(j)] = [lower, upper]
        for n, p in enumerate(stock):
            for r, h in enumerate(receiver):
                histories = [route(root, q, (j, n, r)) for root in range(2) for q in range(2)]
                safe = all(result is not None for result in histories)
                assert safe == (lower <= n <= upper and r+sum(MECH.EMIT) <= RECEIVER_TOP)
                if safe:
                    assert all(res[-1][1:] == histories[0][-1][1:] for res in histories)
                    guaranteed += weight/total_weight*p*h
    return thresholds, guaranteed


def receipt_channel(sigma):
    # Basis for this calculation is the eigenbasis of the actual S23.
    # Kraus operators map the 2-d root to root + material; a classical sign is retained.
    eigenvalues, vectors = np.linalg.eigh(sigma)
    returned = []
    root_only = []
    for port in (0, 1):
        c = sigma[port, 1-port]
        phase_correction = np.diag([np.exp(-1j*np.angle(c)), 1])
        for prob, vector in zip(eigenvalues, vectors.T):
            if prob < 1e-14:
                continue
            event = np.zeros((4, 2), complex)
            for root in range(2):
                spin = root ^ port
                event[2*root+spin, root] = sqrt(prob)*vector[spin]
            for basis in I2:
                root_only.append(np.kron(I2, basis) @ event)
            for bit in (0, 1):
                bra = np.array([1, (-1)**bit])/sqrt(2)
                returned.append(phase_correction @ np.diag([1, (-1)**bit]) @ np.kron(I2, bra) @ event)
    for operators in (returned, root_only):
        assert np.allclose(sum(op.conj().T @ op for op in operators), I2)
    bell = lambda ops: sum(abs(np.trace(op))**2 for op in ops)/4
    assert np.isclose(bell(root_only), .5)
    assert np.isclose(bell(returned), .5+abs(sigma[0, 1]))
    return float(bell(returned))


def run():
    states = material_and_ports()
    inventory = CFG["calibration_start_j_work_receiving"]
    output = {str((r, s)):route(r, s, inventory) for r in range(2) for s in range(2)}
    assert all(rows[-1][1:] == [1, 0, 14] for rows in output.values())
    stats = {}
    for name, weights in states.items():
        rows = [route(0, s, inventory)[0] for s in range(2)]
        impulse = sum(p*row[0] for p, row in zip(weights, rows))
        bill = sum(p*(inventory[1]-row[2]) for p, row in zip(weights, rows))
        stats[name] = [round(weights[0], 9), round(impulse, 9), round(bill, 9)]
    assert np.allclose(stats["holdout"], [5/8, 7/8, 47/8])
    recovered = {}
    for name, weights in states.items():
        vector = np.sqrt(weights)*np.array([1, np.exp(0.37j)])
        rho = np.outer(vector, vector.conj())
        recovered[name] = round(receipt_channel(rho), 10)
        assert np.isclose(receipt_channel(np.diag(weights)), .5)
        # Matching-phase attenuator gives exact return on both heralded outcomes.
        if min(weights) > 1e-12:
            for flag in (0, 1):
                singular = np.sqrt(weights if flag == 0 else list(reversed(weights)))
                filter_gate = np.diag(min(singular)/singular)
                assert np.allclose(filter_gate @ np.diag(singular), min(singular)*I2)
    covariance = {}
    for label, assignments in (("together", [(0, 0), (-1, 1)]),
                               ("reversed", [(0, 1), (-1, 0)])):
        increments = [route(0, q, (j, 12, 0))[0][1]**2-j**2 for j,q in assignments]
        mean_k = np.mean([KICKS[q] for _,q in assignments])
        covariance[label] = [float(mean_k), float(np.mean(increments))]
    assert covariance == {"together": [.5,3.5], "reversed": [.5,.5]}
    thresholds, rate = source_yield()
    return {"accepted_two_payment_histories_k_j_work_receiver": output,
            "first_role0_probability_large_k_mean_k_mean_bill":stats,
            "bounds_on_initial_work_for_every_input_at_each_j": thresholds,
            "thermal_inventory_universal_acceptance": round(rate,10),
            "including_independent_same_root_material_preparation": round(rate/3,10),
            "fully_marked_first_impulse_accessible_material_best_Bell": recovered,
            "same_root_material_unavailable_after_mark_best_Bell_for_fixed_recovery": .5,
            "same_marginals_mean_k_and_kinetic_gain":covariance}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = run()
    if args.check:
        assert values == json.loads((HERE / "results.json").read_bytes())
        print("2230 verified same-seed spin router, settled recoil, public parity record and conditional recovery.")
    else:
        print(json.dumps(values, indent=2))
