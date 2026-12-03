"""Check deadline-limited one-cell delivery and recovery of a separately scrambled qutrit."""
import argparse
from fractions import Fraction as F
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-11)


def act(state, gate, axes):
    rest = [i for i in range(state.ndim) if i not in axes]
    order = list(axes) + rest
    active = state.transpose(order).reshape(len(gate), -1)
    return (gate @ active).reshape(state.shape).transpose(np.argsort(order))


def material(cfg):
    old = runpy.run_path(str(HERE / cfg["old_contact"]))
    gate = old["build_contact"](json.loads((HERE / cfg["old_contact_inputs"]).read_bytes()))
    tree = runpy.run_path(str(HERE / cfg["old_tree"]))
    for sign in (0, 1):
        source = tree["prepared_leaf_pairs"](sign)[0]
        pairs = tree["block"](source, cfg["sector"])
        close(pairs, np.eye(3)*pairs[0, 0])
        close(abs(pairs[0, 0])**2, 1/8)
    # C,A1,B1,A2,B2,A3,B3, first relay, second relay, work cell. Bit 0 is +.
    start = np.zeros((2,)*10, complex)
    start[(0,) + (1,)*9] = 1
    local_swap = np.eye(4)[[0, 2, 1, 3]]
    outputs = []
    for j in range(3):
        staged = start.copy()
        for _ in range(j):
            staged = act(staged, gate, [0, 1, 2])
            staged = act(staged, gate, [0, 3, 4])
        staged = act(staged, gate, [0, 5, 6])
        actual_port = [5, 1, 3][j]
        initial_word = [1]*10
        initial_word[actual_port] = initial_word[actual_port+1] = 0
        close(staged[tuple(initial_word)], 1)
        close(np.linalg.norm(staged), 1)
        for a, pick in enumerate([5, 1, 3]):
            passed = staged
            for edge in ([pick, 7], [7, 8], [8, 9]):
                passed = act(passed, local_swap, edge)
            target = initial_word.copy()
            if a == j:
                target[pick], target[9] = 1, 0
            close(passed[tuple(target)], 1)
            close(np.linalg.norm(passed), 1)
            assert sum(target[i] == 0 for i in (0,1,3,5,7,8,9)) == 1
            assert sum(target[i] == 0 for i in (0,2,4,6)) == 1
        outputs.append(cfg["three_physical_ports_for_j_0_1_2"][j])
    return outputs, F(3,8)


def tables(flip):
    one_bit = [[(1-flip if y == int(j != 0) else flip)/3 for j in range(3)]
               for y in range(2)]
    return {"no_page": [[F(1,3)]*3], "one_bit": one_bit,
            "full_page": [[F(int(y == j),3) for j in range(3)] for y in range(3)]}


def quality(joint):
    # Subnormalized weights; each record includes the claim and the response.
    groups = [sorted(row, reverse=True) for row in joint]
    pay = sum(row[0] for row in groups)
    returned = sum(sum(row[:2]) for row in groups)
    exact = sum(sum(row) if row[2] == 0 else row[0] for row in groups)
    for row in joint:
        pay_by_action, fidelity_by_action = [], []
        for a in range(3):
            pay_by_action.append(row[a])
            fidelity_by_action.append(row[a] + max(row[j] for j in range(3) if j != a))
        close(float(max(fidelity_by_action)), float(sum(sorted(row)[-2:])))
        assert fidelity_by_action[np.argmax(pay_by_action)] == max(fidelity_by_action)
    return {"net_work_in_gap_units":str(pay),"return_without_receipt":str(pay),
            "return_with_receipt":str(returned),"heralded_exact_return":str(exact)}


def routed_test(joint, orientation):
    swap01, swap12 = np.eye(3)[[1,0,2]], np.eye(3)[[0,2,1]]
    cycle = swap01 @ swap12
    close(cycle, np.roll(np.eye(3),1,axis=0))
    omega = np.eye(3).reshape(-1)/np.sqrt(3)
    pay = F(0)
    echo = F(0)
    both = F(0)
    for row in joint:
        a = max(range(3), key=lambda j: row[j])
        for j, weight in enumerate(row):
            hit = j == a
            remaining = [j0 for j0 in range(3) if j0 != a]
            guess = a if hit else max(remaining, key=lambda k: row[k])
            channel = np.linalg.matrix_power(cycle,(orientation*j-guess)%3)
            fidelity = abs(np.vdot(omega,np.kron(channel,np.eye(3))@omega))**2
            exact = int((orientation*j-guess)%3 == 0)
            close(fidelity, exact)
            pay += weight * hit
            echo += weight * exact
            both += weight * hit * exact
    return pay, echo, both


def run():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    ports, q = material(cfg)
    clean=tables(F(0))
    noisy=tables(F(cfg["example_flip_probability"]))["one_bit"]
    summary={key:quality(value) for key,value in clean.items()}
    summary["noisy_one_bit"]=quality(noisy)
    assert summary["noisy_one_bit"]["return_with_receipt"]=="29/30"
    assert summary["noisy_one_bit"]["heralded_exact_return"]=="19/30"
    # Exhaust every deterministic binary page and every possible per-page claim.
    # Randomized classical encoders cannot beat these cardinality bounds.
    opts=[]
    for message in itertools.product(range(2),repeat=3):
        for action in itertools.product(range(3),repeat=2):
            hit=sum(action[message[j]]==j for j in range(3))
            distinct=len({(message[j],action[message[j]]==j) for j in range(3)})
            opts.append((hit,distinct))
    assert (max(p for p,_ in opts),max(f for _,f in opts))==(2,3) and (2,3) in opts
    comparisons={}
    for name, sign in (("registered",1),("reversed_business",-1)):
        pay,echo,both=routed_test(clean["one_bit"],sign)
        comparisons[name]={"ready_pay":str(pay),"ready_Bell":str(echo),
            "per_two_ready_roots_net_in_gap_units":str(q*q*pay),
            "per_two_ready_roots_original_word_click":str(q**3*echo),
            "per_two_ready_roots_actual_delivery_and_original_word":str(q**3*both)}
    assert comparisons["registered"]["per_two_ready_roots_original_word_click"]=="27/512"
    assert comparisons["reversed_business"]["per_two_ready_roots_original_word_click"]=="9/512"
    assert routed_test(noisy,1)[:2]==(F(19,30),F(29,30))
    return {"physical_port_order":ports,"one_root_eligibility":str(q),
            "two_root_eligibility":str(q*q),"address_qualities_given_both_eligible":summary,
            "one_bit_held_out":comparisons}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    canonical=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode("utf8")
    dest=HERE/"results.json"
    if args.check:
        if canonical!=dest.read_bytes():
            raise SystemExit("Stored results differ")
    else:
        dest.write_bytes(canonical)
    print("2031",hashlib.sha256(canonical).hexdigest()[:12])
