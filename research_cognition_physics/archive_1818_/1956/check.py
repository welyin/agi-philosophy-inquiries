"""Operate the three-birth relational register on the two existing heat sites."""
import argparse
import hashlib
import itertools
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
BASIS = list(itertools.product(range(2), repeat=6))  # control, RF_a, A, B, link, RF_b


def same(left, right):
    np.testing.assert_allclose(left, right, atol=5e-13, rtol=0)


def embed(gate, rf):
    axes = (0, rf, 2, 3)
    idle = [i for i in range(6) if i not in axes]
    full = np.zeros((64, 64), complex)
    for i, word in enumerate(BASIS):
        for j, other in enumerate(BASIS):
            if all(word[k] == other[k] for k in idle):
                a = sum(word[k] << (3-t) for t,k in enumerate(axes))
                b = sum(other[k] << (3-t) for t,k in enumerate(axes))
                full[i,j] = gate[a,b]
    return full


def swap_slots(a, b):
    dest = []
    for word in BASIS:
        image = list(word)
        image[a], image[b] = image[b], image[a]
        dest.append(BASIS.index(tuple(image)))
    return np.eye(64)[:,dest]


def full_route(api):
    gate = api["gate"]
    # The upper RF starts empty; correct the -i of its capture on the filled branch.
    upper_phase = np.diag([1j**w[5] for w in BASIS])
    receive = upper_phase @ embed(gate(I,3,math.pi/2),5)
    move = swap_slots(1,4) @ swap_slots(4,5) @ receive
    rf_phase = np.diag([1j**w[1] for w in BASIS])
    def signed_pulse(axis):
        return embed(gate(-axis,2,-math.pi/4) @ gate(axis,2,math.pi/4),1)
    action = rf_phase @ signed_pulse(Y) @ rf_phase.conj().T @ signed_pulse(X)
    actual = move.conj().T @ action @ move
    energy = np.diag([sum(w[1:]) for w in BASIS])
    same(actual.conj().T @ actual, np.eye(64))
    same(energy @ actual, actual @ energy)
    ready = [i for i,w in enumerate(BASIS) if w[1]==w[4]==w[5]==0]
    reduced = actual[np.ix_(ready,ready)]
    same(reduced.conj().T @ reduced,np.eye(8))
    ideal = np.eye(8,dtype=complex)
    pair = [6,1]  # control=1, A B=10; control=0, A B=01
    ideal[np.ix_(pair,pair)] = -1j*X
    same(reduced, ideal)
    return reduced


def entropy_binary(p):
    return sum(-t*math.log(t) for t in (p,1-p) if t > 0)


def imported(path):
    return runpy.run_path(str(HERE/path))


def read(path):
    return json.loads((HERE/path).read_bytes())


def calculate(inp):
    births = imported(inp["tree_api"])
    cfg = read(inp["tree_parameters"])
    birth = births["birth_in_sign_basis"](cfg["seed"])
    actual_tree = births["actual_carriers"](birth)
    relative = np.kron(birth,birth) @ np.eye(4)[:,[0,1,3,2]]
    born = np.kron(I,I[:,[1]])
    same(actual_tree,relative @ born)
    api = imported(inp["bare_contact"])
    sorter = full_route(api)
    code = np.kron(relative,np.eye(4))
    code_action = code @ np.kron(I,sorter) @ code.conj().T + np.eye(64)-code@code.conj().T
    same(code_action @ np.kron(actual_tree,np.eye(4)),
         code @ np.kron(I,sorter @ np.kron(I[:,[1]],np.eye(4))))
    old = imported(inp["thermal_api"])
    route = imported(inp["route_api"])
    device,_ = route["routed_operation"](math.pi/3,math.pi/4,api)
    dark = old["record"](device,old["YM"],old["YP"])
    s = abs(api["old_transfer"]()[0,0])**2
    same(dark, np.diag([0,0,5/32,1/32]))
    p = read(inp["thermal_inputs"])
    pa,pb = p["probability_excited_A"],p["probability_excited_B"]
    clock = read(inp["clock_results"])["clock_K"]
    n_b = np.diag([0,1,0,1])
    n_a = np.diag([0,0,1,1])
    result = {}
    for name,a,b,zi in [("old_product",pa,pb,0),("same_clock_temperature",pa,pa,0),
                          ("transfer_cold_to_hot",pb,pa,0),("coherent_plus",pa,pb,1),
                          ("coherent_minus",pa,pb,-1)]:
        c = a*b
        z = 1j*zi*inp["test_exchange_coherence_im"]
        rho = old["make_state"](a,b,c,z)
        output = sorter @ np.kron(np.diag([0,1]),rho) @ sorter.conj().T
        reduced = output.reshape(2,4,2,4)
        rel = np.trace(reduced,axis1=1,axis2=3)
        heat = np.trace(reduced,axis1=0,axis2=2)
        q,r = a-c,b-c
        raw_dark = s*np.trace(dark@rho).real
        same(q,8*raw_dark/s-a/4)
        same(np.trace(n_b@(heat-rho)),q)
        same(np.trace(n_a@(heat-rho)),-q)
        same(heat,np.diag([1-a-b+c,q+r,0,c]))
        same(rel,[[q,-1j*z.conjugate()],[1j*z,1-q]])
        predicted_block = np.diag([-1j,1]) @ rho[np.ix_([2,1],[2,1])] @ np.diag([1j,1])
        same(reduced[:,1,:,1],predicted_block)
        same(sorter.conj().T @ output @ sorter,np.kron(np.diag([0,1]),rho))
        mix = (1+math.hypot(q-r,2*abs(z))/(q+r))/2
        entropy_lost_by_heat = (q+r)*entropy_binary(mix)
        eigs = np.linalg.eigvalsh(rho[np.ix_([2,1],[2,1])])
        max_returned = eigs[-1]-r
        same(q-max_returned,eigs[0])
        result[name] = {"A_before":a,"B_before":b,"D_per_old_raw_trial":raw_dark,
            "A_after":a-q,"B_after":b+q,"transfer_per_ready_tree":q,"upper_proper_energy_in_lower_gap_units":q/clock,
            "Pr_final_AB_01":q+r,"mean_X_relation":np.trace(X@rel).real,
            "mean_Y_relation":np.trace(Y@rel).real,"bath_entropy_decrease_nats":entropy_lost_by_heat,
            "max_transfer_if_relation_and_all_auxiliaries_return":max_returned,
            "extra_capacity_bought_by_spending_relation":eigs[0],
            "heat_with_stale_relation_probability_0p1":q-inp["relative_register_error_example"]*(q+r)}
    return {"birth_payments":[3,1,3],"matched_generated_columns_including_ancestor_and_thermal_input":8,
        "raw_calibration_success":s,"K":clock,"examples":result,
        "energy_budget_error_per_ready_tree_if_only_dark_rate_has_error":
        8*inp["dark_rate_absolute_tolerance_example"]/s}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),11) or 0.0
    return x


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=clean(calculate(read("inputs.json")))
    wire=(json.dumps(data,indent=2)+"\n").encode()
    target=HERE/"results.json"
    if parser.parse_args().check:
        assert data==json.loads(target.read_bytes()), "Stored results differ"
    else:
        target.write_bytes(wire)
    print("1956 verified",hashlib.sha256(wire).hexdigest()[:12])
