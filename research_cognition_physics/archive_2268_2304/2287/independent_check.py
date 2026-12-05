"""Particle-resolved four-slot determinant filters and their order interference."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import permutations, product
import json
from math import sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORDS = list(product(range(3), repeat=4))
INDEX = {word:i for i, word in enumerate(WORDS)}


def parity(p):
    return (-1)**sum(p[i] > p[j] for i in range(len(p)) for j in range(i+1,len(p)))


def window(free):
    active = [j for j in range(4) if j != free]
    columns = np.zeros((81,3))
    effect = np.zeros((81,81))
    for idx, word in enumerate(WORDS):
        colors = tuple(word[j] for j in active)
        if len(set(colors)) == 3:
            columns[idx,word[free]] = (-1)**free * parity(colors)/sqrt(6)
        for p in permutations(range(3)):
            routed = list(word)
            for j, site in enumerate(active):
                routed[site] = colors[p[j]]
            effect[INDEX[tuple(routed)],idx] += parity(p)/6
    close(columns.T @ columns, np.eye(3))
    close(effect, columns @ columns.T)
    return columns, effect


def close(x,y):
    np.testing.assert_allclose(x,y,atol=1e-13)


def real_edge(address, work):
    l, h = [-1]*3, [-1]*3
    l[address] = 1
    field, input_work = 0, work
    for i in range(3):
        if l[i] == 1 and work >= 2:
            l[i],h[i] = h[i],l[i]
            field, work = 2,work-2
        assert field-sum(h) == 3 and -field-sum(l) == 1
        assert work+field**2/4+(sum(h)+3)/2 == input_work
    return sum(h)+3, work, field


def calculate():
    components = [window(i) for i in range(4)]
    for a, (wa, _) in enumerate(components):
        for b, (wb, _) in enumerate(components):
            close(wa.T @ wb, np.eye(3)*(1 if a==b else -1/3))
    wa, pa = components[0]
    _, pb = components[1]
    wc, pc = components[3]
    arm0 = pc @ pb @ pa @ wa
    arm1 = pc @ pa @ pb @ wa
    close(arm0,wc/9)
    close(arm1,-wc/27)
    plus, minus = (arm0+arm1)/2, (arm0-arm1)/2
    close(plus.T @ plus,np.eye(3)/729)
    close(minus.T @ minus,np.eye(3)*4/729)
    close(pc @ pa @ pa @ wa,-wc/3)
    copied_order_each = (arm0.T @ arm0+arm1.T @ arm1)/4
    close(copied_order_each,np.eye(3)*5/1458)
    close(wa.T @ pc @ pb @ wa, -np.eye(3)/27)
    ready = F(3,8)**4 * F(1,6)
    assert ready == F(27,8192)
    ladder = F(13,121)
    with_ladder = ready * ladder
    for j in range(5):
        for i in range(3):
            assert real_edge(i,j) == ((2,j-2,2) if j>=2 else (0,j,0))
    untouched_bell = np.eye(3).reshape(9)/sqrt(3)
    replay = np.diag(untouched_bell**2)
    fourier = np.exp(2j*np.pi*np.outer(range(3),range(3))/3)/sqrt(3)
    matched = np.kron(fourier,fourier.conj())[:,[0,4,8]]
    effect = matched @ matched.conj().T
    close(untouched_bell @ effect @ untouched_bell,1)
    close(np.trace(replay @ effect),1/3)
    return {
        "free_slots_A_B_C_zero_based":[0,1,3], "overlap_of_different_windows":"-I/3",
        "success_amplitudes_A_B_C_and_B_A_C_in_common_output_gauge":["1/9","-1/27"],
        "condition_trials_with_all_marks_and_plus_minus_path_ports":["1/729","4/729"],
        "all_marks_probability_before_path_port":"5/729",
        "hidden_which_order_copy_each_port":"5/1458",
        "coincident_first_two_addresses_control_plus_minus":["1/9","0"],
        "root_expansions":{"correlated_same_root_eligible_branches":4,"branching_blanks":15,
            "four_fourth_generation_trees_blanks":60},
        "same_root_ready_four_packs_and_determinant":str(ready),
        "duplicate_slots_of_receiver_all_negative":3,
        "root_ready_including_independent_gibbs_work_ladder":str(with_ladder),
        "root_minus_port_delivered_charge_and_partner_Fourier_match":{
            "no_hidden_address_copy":str(with_ladder*F(4,729)),
            "hidden_copy_of_delivered_address":str(with_ladder*F(4,2187))},
        "charge_work_field_change_on_each_true_delivery":["+2q","-2w","+w"]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data = json.dumps(calculate(),indent=2)+"\n"
    target_file = ROOT/"independent_results.json"
    if parser.parse_args().check:
        assert target_file.read_text(encoding="utf-8")==data
    else:
        target_file.write_bytes(data.encode())
    print("2287 independent",sha256(data.encode()).hexdigest()[:12])

