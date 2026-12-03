"""Exact public inventory dynamics of three finite, independently addressed banks."""
import argparse
from collections import deque
from fractions import Fraction
from itertools import product
from math import factorial, prod
from pathlib import Path
import hashlib
import json

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE/"inputs.json").read_bytes())
P0 = DATA["parent_ground_excited"]
A0 = DATA["child_A_empty_highplus_highminus_lowplus_lowminus"]
B0 = DATA["child_B_empty_highplus_highminus_lowplus_lowminus"]
ROUTES = DATA["routes_A_and_B_local_indices"]
DEN = sum(P0)*sum(A0)*sum(B0)
HIT = Fraction(str(DATA["calibrated_equal_transition_probability"]))


def inventory(x):
    delta = sum(x)
    p = [P0[0]+delta,P0[1]-delta]
    a,b = A0.copy(),B0.copy()
    a[0] -= delta
    b[0] -= delta
    for n,(ia,ib) in zip(x,ROUTES):
        a[ia] += n
        b[ib] += n
    return p,a,b


def transitions(x):
    p,a,b = inventory(x)
    for k,(ia,ib) in enumerate(ROUTES):
        for sign,ways in ((1,p[1]*a[0]*b[0]),(-1,p[0]*a[ia]*b[ib])):
            if ways:
                new = list(x)
                new[k] += sign
                yield tuple(new), HIT*ways*Fraction(str(DATA["route_choice_probability"]))/DEN


def multinomial(counts):
    return factorial(sum(counts))//prod(factorial(k) for k in counts)


def probabilities(rows):
    return [round(float(n),11)+0. for n in rows]


def coherent_address_test():
    # Three two-slot banks of occupation one, and an isolated old partner.
    first = (1,0,0,1,0,1)
    second = tuple(1-i for i in first)
    psi = np.zeros((2,)*7,complex)
    psi[first] = np.array([1.,0.])/np.sqrt(2)
    psi[second] = np.array([1.,1.])/2
    reduced = lambda v: v.reshape(64,2).T @ v.reshape(64,2).conj()
    old = reduced(psi)
    after = np.zeros((2,2),complex)
    same = np.zeros_like(after)
    retained = None
    for i,j,k in product(range(2),repeat=3):
        axes = (i,2+j,4+k)
        out = np.zeros_like(psi)
        for bits in product(range(2),repeat=6):
            if tuple(bits[a] for a in axes) == (1,0,0):
                new = list(bits)
                for a in axes:
                    new[a] = 1-new[a]
                out[tuple(new)] = psi[bits]
        ref = reduced(out)
        after += ref/8
        if i==j==k:
            same += ref/2
        if (i,j,k)==(0,0,0):
            retained = ref/ref.trace()
    assert np.allclose(after,old/8)
    assert np.allclose(same,old/2)
    return {"independent_forward_probability_full_swap":round(float(after.trace().real),9),
            "common_index_forward_probability_full_swap":round(float(same.trace().real),9),
            "partner_change_when_success_address_000_is_disclosed_TD":round(float(
                np.abs(np.linalg.eigvalsh(retained-old)).sum()/2),9)}


def run():
    first = (0,0,0,0)
    pending = deque([first])
    connected = {first}
    while pending:
        x = pending.popleft()
        for nxt,rate in transitions(x):
            if nxt not in connected:
                connected.add(nxt)
                pending.append(nxt)
    states = sorted(connected)
    assert set(states)=={x for x in product(range(-1,5), repeat=4) if sum(x)<=1}
    index = {x:i for i,x in enumerate(states)}
    weights = [prod(multinomial(c) for c in inventory(x)) for x in states]
    matrix = np.zeros((len(states),len(states)))
    for x,i in index.items():
        for nxt, rate in transitions(x):
            j = index[nxt]
            assert weights[i]*rate == weights[j]*dict(transitions(nxt))[x]
            matrix[i,j] = float(rate)
        matrix[i,i] = 1-matrix[i].sum()
    pi = np.array([v/sum(weights) for v in weights])
    assert np.allclose(pi@matrix,pi,rtol=0,atol=2e-15)
    local1 = np.array([[bank[lev]/sum(bank) for bank,lev in zip(inventory(x),(1,0,0))]
                       for x in states])
    # A held-out calibration deliberately ignores the public inventory.
    conditional_qualified = local1.prod(axis=1)
    true_flux = pi @ conditional_qualified * float(HIT)
    wrong_flux = (pi @ local1).prod()*float(HIT)
    local_rev = np.array([[bank[lev]/sum(bank) for bank,lev in zip(inventory(x),(0,1,4))]
                          for x in states])
    true_reverse = (pi @ local_rev.prod(axis=1))*float(HIT)
    wrong_reverse = (pi @ local_rev).prod()*float(HIT)
    assert np.isclose(true_flux,true_reverse)
    assert abs(wrong_flux-wrong_reverse)>1e-5
    parent, a, b = inventory(first)
    start = HIT*parent[1]*a[0]*b[0]/DEN
    parent, a, b = inventory((1,0,0,0))
    repeat = HIT*parent[0]*a[1]*b[4]/DEN
    other = HIT*parent[0]*a[2]*b[3]/DEN
    assert parent[1]==0
    # The tables below are conditional on choosing the named route on each trial.
    return {"coherent_three_bank_test":coherent_address_test(),
            "reachable_public_inventories":len(states),
            "first_forward_and_reverse_each":str(start),
            "first_forward_then_same_route_reverse_given_first":str(repeat),
            "first_forward_then_cross_route_reverse_given_first":str(other),
            "conditional_same_reverse_enhancement":str(repeat/start),
            "initial_per_route_forward_reverse_then_two_reverse_options":probabilities([start,start,repeat,other]),
            "stationary_true_forward_reverse_per_named_route":probabilities([true_flux,true_reverse]),
            "stationary_product_of_averaged_one_station_tickets":probabilities([wrong_flux,wrong_reverse]),
            "secret_address_uniform_one_block_success":str(Fraction(DEN,2**(DEN-1).bit_length())),
            "all_opportunities_in_one_address_block":2**(DEN-1).bit_length(),
            "distinct_address_triples":DEN}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    blob=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if cli.parse_args().check:
        if json.loads(path.read_bytes())!=json.loads(blob):
            raise ValueError("changed inventory result")
    else:
        path.write_bytes(blob)
    print("2255 finite inventories",hashlib.sha256(blob).hexdigest()[:12])
