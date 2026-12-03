"""Repeat a real double-receipt refund, keeping both a source partner and the history."""
import argparse
import itertools
import json
from math import cos, log2, pi, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def gate_on_thermal_pair(theta):
    gate = np.eye(4)
    gate[1:3,1:3] = [[cos(theta),-sin(theta)],[sin(theta),cos(theta)]]
    return gate


def physical_cycle(theta):
    # Order: material gauge, two-level heat source, Alice's page, Bob's page.
    # The old material multiplicity qubit is a spectator of every registered gate.
    page_copies = []
    for bit in (1,2):
        dest = [i ^ bit if i & 4 else i for i in range(16)]
        page_copies.append(np.eye(16)[:, dest])
    write = page_copies[1] @ page_copies[0]
    first = np.kron(gate_on_thermal_pair(theta),np.eye(4))
    refund = np.eye(16)
    both_authorize = [3,7,11,15]
    refund[np.ix_(both_authorize,both_authorize)] = gate_on_thermal_pair(-pi/2)
    final = refund @ write @ first @ write
    assert np.allclose(final.T @ final,np.eye(16))
    incoming = np.array([0,4])
    assert np.allclose(final[[i for i in range(16) if i not in (0,4,3,7)]][:,incoming],0)
    return [final[np.ix_(incoming+page,incoming)] for page in (0,3)]


def binary_entropy(p):
    if p == 0 or p == 1:
        return 0.0
    return -p*log2(p)-(1-p)*log2(1-p)


def run():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    n, p = cfg["rounds"], cfg["source_high_probability"]
    theta = pi*cfg["first_exchange_angle_over_pi"]
    w, c = sin(theta)**2, cos(theta)
    local = physical_cycle(theta)
    assert np.allclose(local[0],np.diag([1,c]))
    assert np.allclose(local[1],np.diag([0,sqrt(w)]))
    # A physical fixed-energy two-rail test, as opposed to using a bare superposition.
    psi = np.array([0,sqrt(1-p),sqrt(p),0])
    plus = np.array([0,1,1,0])/sqrt(2)
    rho = np.zeros((4,4))
    weights = {}
    recover_rate = 0.0
    for history in itertools.product((0,1),repeat=n):
        k = np.eye(2)
        for f in history:
            k = local[f] @ k
        recover_rate += np.linalg.svd(k,compute_uv=False)[-1]**2
        vec = np.kron(k,np.eye(2)) @ psi
        weight = vec @ vec
        weights[history] = weight
        rho += np.outer(vec,vec)
        expected = p * w**sum(history) * (1-w)**(n-sum(history))
        if sum(history) == 0:
            expected += 1-p
        assert np.isclose(weight,expected)
    assert np.isclose(sum(weights.values()),1)
    assert np.isclose(recover_rate,(1-w)**n)
    assert np.allclose(np.trace(rho.reshape(2,2,2,2),axis1=1,axis2=3),np.diag([1-p,p]))
    overlap, plus_read = psi @ rho @ psi, plus @ rho @ plus
    assert np.isclose(overlap,(1-p)**2+p**2+2*p*(1-p)*c**n)
    assert np.isclose(plus_read,0.5+sqrt(p*(1-p))*c**n)
    # Two-cycle independent interference readout, optionally recording the
    # initial source energy in a permanently distinguishable register.
    two_step = np.zeros((4,4))
    for path in itertools.product(local, repeat=2):
        vec = np.kron(path[1] @ path[0], np.eye(2)) @ psi
        two_step += np.outer(vec,vec)
    minus = np.array([0,1,-1,0])/sqrt(2)
    two_ports = [float(axis @ two_step @ axis) for axis in (plus,minus)]
    logged = np.diag(np.diag(two_step))
    assert np.allclose([axis @ logged @ axis for axis in (plus,minus)],[0.5,0.5])
    assert np.isclose(sum(two_ports),1)
    assert np.isclose(psi @ two_step @ psi,(1-p)**2+p**2+2*p*(1-p)*c**2)
    blank = weights[(0,)*n]
    entropy = -sum(x*log2(x) for x in weights.values())
    posterior_hot_if_blank = p*(1-w)**n/blank
    assert np.isclose(entropy,binary_entropy(p)+p*n*binary_entropy(w)-blank*binary_entropy(posterior_hot_if_blank))
    output = dict(all_zero_history_shared=blank, all_zero_history_fresh=(1-p*w)**n,
                  both_first_and_second_real_pay=sum(x for h,x in weights.items() if h[0] and h[1]),
                  conditional_next_real_pay_after_blank=w*posterior_hot_if_blank,
                  conditional_next_real_pay_after_any_positive=w,
                  two_rail_overlap_after_reuse=overlap, two_rail_plus_probability=plus_read,
                  exact_unknown_recovery_all_prep= recover_rate, history_entropy_bits=entropy,
                  history_entropy_bits_given_returned_source=p*n*binary_entropy(w))
    result = {k:round(float(v),10) for k,v in output.items()}
    result["two_cycle_complementary_port_settings"] = [round(v,10) for v in two_ports]
    result["two_cycle_early_source_energy_logged_port_settings"] = [0.5,0.5]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("Two local receipts, returned thermal source, original partner and all histories verified")
    else:
        print(json.dumps(result,indent=2))
