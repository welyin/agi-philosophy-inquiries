"""Two true three-leaf Bell pairs, opposite swap sectors and an unseen sector phase."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
D = 3
I = np.eye(D*D, dtype=complex)
S = np.eye(D*D).reshape(D,D,D,D).transpose(1,0,2,3).reshape(D*D,D*D)
P = ((I+S)/2, (I-S)/2)


def close(a,b):
    np.testing.assert_allclose(a,b, atol=1e-12, rtol=0)


def f(x):
    return round(float(np.real(x)), 12) + 0.


def evolve(ops, rho):
    return sum(k @ rho @ k.conj().T for k in ops)


def actual_joint(ops, source):
    # Coefficient matrix: high packets are the row index, low partners the column index.
    received = [k @ source for k in ops]
    table = np.array([[sum(np.linalg.norm(pj @ r @ pi.T)**2 for r in received)
                       for pj in P] for pi in P])
    formula = np.array([[sum(np.linalg.norm(pj @ k @ pi)**2 for k in ops)/9
                         for pj in P] for pi in P])
    close(table,formula)
    return table


def hist(table):
    return [[f(x) for x in row] for row in table]


def calculate():
    old = runpy.run_path(str(HERE.parent/"2009"/"independent_check.py"))
    raw, _, _ = old["prepared_leaf_pairs"](1)
    sector = old["block"](raw,1)
    weight = np.linalg.norm(sector)**2
    close(weight,3/8)
    source = np.kron(sector,sector)/weight
    close(source,source[0,0]*I)
    x = np.array([[0,1,0],[1,0,0],[0,0,0]], complex)
    y = np.array([[0,-1j,0],[1j,0,0],[0,0,0]], complex)
    ob = np.kron(x,y)
    # Independent preparation holdout at the low station: partner words (1,2).
    tag = 1  # zero-based tensor index of the ordered word (1,2)
    expected_addresses = np.zeros(D*D)
    expected_addresses[[1,3]] = .5
    probe = {"positive_sector_phase":[(I-1j*S)/np.sqrt(2)],
             "negative_sector_phase":[(I+1j*S)/np.sqrt(2)],
             "copied_parity":list(P)}
    measured = {}
    for key, ops in probe.items():
        close(sum(k.conj().T @ k for k in ops),I)
        table = actual_joint(ops,source)
        close(table, np.diag([2/3,1/3]))
        # Independently check the full one-use map on all matrix units with the
        # companion's unknown state traced to I/3. Exchange symmetry covers both slots.
        for a,b in product(range(D), repeat=2):
            unit = np.zeros((D,D), complex)
            unit[a,b] = 1.
            result = evolve(ops,np.kron(unit,np.eye(D)/D)).reshape(D,D,D,D)
            close(np.trace(result,axis1=1,axis2=3),(unit+np.trace(unit)*np.eye(D)/D)/2)
        chosen = source[:,tag]
        probability = np.vdot(chosen,chosen).real
        state = evolve(ops,np.outer(chosen,chosen.conj())/probability)
        signed = np.trace(ob @ state).real
        close(np.diag(state),expected_addresses)
        measured[key] = {"low_first_high_second_parity":hist(table),
                         "low_word_probability":f(probability),
                         "high_X_times_Y_on_that_word":f(signed),
                         "signed_per_two_ready_roots_before_transport":f(weight**2*probability*signed)}
    close([v["high_X_times_Y_on_that_word"] for v in measured.values()],[1,-1,0])
    z = np.diag(np.exp(2j*np.pi*np.arange(D)/D))
    powers = [np.linalg.matrix_power(z,i) for i in range(D)]
    shared = [np.kron(u,u)/np.sqrt(D) for u in powers]
    independent = [np.kron(u,v)/D for u,v in product(powers, repeat=2)]
    common_table = actual_joint(shared,source)
    fresh_table = actual_joint(independent,source)
    close(common_table, np.diag([2/3,1/3]))
    close(fresh_table, [[1/2,1/6],[1/6,1/6]])
    rate = json.loads((HERE.parent/"2010"/"results.json").read_bytes())["static_fixture"]["packet_transferred"]
    return {"before_any_parity_selection": True, "preparation_probability_per_two_full_roots":f(weight**2),
            "symmetric_antisymmetric_dims":[6,3],"parity_preserving_docks":measured,
            "same_single_dephasing_phase_per_batch_vs_independently":{
                "common":hist(common_table), "independent":hist(fresh_table)},
            "only_if_two_independent_restored_transfer_stocks":{
                "pair_transport":f(rate**2), "tagged_word_rate_per_two_ready_roots":f(rate**2/64)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = (json.dumps(calculate(),indent=2)+"\n").encode("utf-8")
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes() != result:
            raise SystemExit("2011 independent results differ")
    else:
        path.write_bytes(result)
    print("2011 independent",hashlib.sha256(result).hexdigest()[:12])
