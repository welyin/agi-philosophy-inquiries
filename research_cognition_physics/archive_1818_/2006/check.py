"""Check the physical rebirth circuit, its channel, and the calibration holdouts."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
SIGNS = (0, 1)  # +Y, -Y


def close(got, wanted):
    np.testing.assert_allclose(got, wanted, rtol=0, atol=3e-12)


def build_contact(config):
    roles = runpy.run_path(str(HERE / config["role_rule"]))
    original = runpy.run_path(str(HERE / config["birth_gate"]))
    birth, _ = original["original"]()
    basis = np.array([[1, 1], [1j, -1j]]) / np.sqrt(2)
    close(basis.conj().T @ original["Y"] @ basis, np.diag([1, -1]))
    reference = json.loads((HERE / config["registered_clock_and_charge"]).read_bytes())
    roles["check_gate"](birth, original["Y"], reference)
    embed = np.zeros((64, 8), complex)
    for t in range(4):
        left, right = roles["children"](t, 0)
        for i, j in product(SIGNS, repeat=2):
            embed[(2*left + i)*8 + 2*right + j, 2*t:2*t+2] = birth[2*i+j]
    gate = np.block([[np.zeros((8, 8)), embed.conj().T],
                     [embed, np.eye(64) - embed @ embed.conj().T]])
    act = np.kron(gate, np.eye(2))
    swap = np.eye(144)
    # Source sector indices 2,3 are the reconstructed A qubit.
    swap[4:8, 4:8] = np.eye(4)[[0, 2, 1, 3]]
    all_steps = act @ swap @ act
    close(all_steps @ all_steps, np.eye(144))
    # Load active (C,B) into the same adjacent pair, plus an independent A.
    data = np.zeros((144, 8), complex)
    for ci, ai, bi in product(SIGNS, repeat=3):
        cb = np.zeros(72, complex)
        for i, j in product(SIGNS, repeat=2):
            cb[8 + (2*3+i)*8 + 2*2+j] = basis[i, ci] * basis[j, bi]
        data[:, 4*ci+2*ai+bi] = np.kron(cb, basis[:, ai])
    contact = data.conj().T @ all_steps @ data
    close(all_steps @ data, data @ contact)
    expected = np.eye(8)
    expected[[3, 4]] = expected[[4, 3]]
    close(contact, expected)
    energies = np.diag([2-2*(ci+ai) for ci, ai, bi in product(SIGNS, repeat=3)])
    charges = np.diag([2-2*(ci+bi) for ci, ai, bi in product(SIGNS, repeat=3)])
    for total in (energies, charges):
        close(contact @ total, total @ contact)
    # Every column of the on-code logical SWAP, including phases.
    for ancestor, store in product(SIGNS, repeat=2):
        before = np.kron(birth @ basis[:, ancestor], basis[:, store])
        after = np.kron(birth @ basis[:, store], basis[:, ancestor])
        # The (C,B,A) computational entries in the full 144-space.
        indices = [(8+(6+i)*8+4+j)*2+k for i,j,k in product(SIGNS,repeat=3)]
        ket = np.zeros(144, complex)
        ket[indices] = before
        wanted = np.zeros_like(ket)
        wanted[indices] = after
        close(all_steps @ ket, wanted)
    return contact


def verify_channel(contact, A, B, both):
    env = np.diag([float(v) for v in (both, A-both, B-both, 1-A-B+both)])
    rise, fall = both, 1-A-B+both
    stay = 1-rise-fall
    for i,j in product(SIGNS,repeat=2):
        unit = np.zeros((2,2))
        unit[i,j] = 1
        full = contact @ np.kron(unit,env) @ contact.conj().T
        reduced = np.trace(full.reshape(2,4,2,4),axis1=1,axis2=3)
        wanted = float(stay)*unit + int(i==j)*np.diag([float(rise),float(fall)])
        close(reduced,wanted)
    return rise, fall, stay


def calculate(config):
    contact = build_contact(config)
    A = F(config["A_excited_probability"])
    B = F(config["B_positive_probability"])
    source = runpy.run_path(str(HERE / config["old_calorimeter"]))
    H = source["H"]
    assert H.tolist() == [0,1,1,2]
    # A physical equal-gap exchange with either bit of the old four-code Gibbs preparation.
    source_path = (HERE / config["old_calorimeter"]).resolve().parent
    thermal = json.loads((source_path / source["CFG"]["calibrated_bath"]).read_bytes())
    excited = F(str(thermal["thermal_test"]["old_excitation"]))
    states = ((1-excited)**2,(1-excited)*excited,excited*(1-excited),excited**2)
    assert sum(states[k] for k in (2,3)) == A
    rise,fall,stay = verify_channel(contact,A,B,A*B)
    eq = rise/(rise+fall)
    assert eq == F(config["meeting_target_positive"])
    assert eq/(1-eq) == A*B/((1-A)*(1-B))
    joint_range = (max(F(0), A+B-1), min(A,B))
    corr = {}
    for both in (*joint_range,A*B):
        r,f,k = verify_channel(contact,A,B,both)
        corr[str(both)] = {"fixed_point":str(r/(r+f)),
                           "change_from_calibrated_equilibrium":str(r-(r+f)*eq),
                           "output_from_half":str(r+k/2)}
    assert len({row["output_from_half"] for row in corr.values()}) == 1
    num=0
    while stay**num > F(config["uniform_trace_distance_goal"]):
        num+=1
    sibling=F(config["C_incoming_logical_ancestor_positive"])
    assert 1-sibling==B
    return {"signs":"plus is the upper energy of A,C and positive charge of B,C",
            "dimensions":{"birth_per_ready_flag":72,"including_A_cell":144,"active_CAB":8},
            "physical_exchange":"(C-,A+,B+) <-> (C+,A-,B-); all six other sign words fixed with no phase",
            "fresh_product":{"up_given_minus":str(rise),"down_given_plus":str(fall),
             "excited_fraction_at_balance":str(eq),"unchanged_channel_weight":str(stay),
             "one_direction_traffic_at_balance":str((1-eq)*rise),
             "first_n_with_uniform_partner_distance_certificate":num,
             "certificate_at_n":round(float(stay**num),11),
             "certificate_at_n_minus_one":round(float(stay**(num-1)),11)},
            "fixed_single_marginals":[str(A),str(B)],"correlated_AB":corr,
            "same_C_A_B_single_marginals":{"C_before":str(sibling),
            "independent_B_after":str(rise+stay*sibling),"physical_birth_sibling_B_after":str(A),
            "outgoing_A_contains_old_encoded_logical_ancestor_every_column":True}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=json.dumps(calculate(json.loads((HERE/"inputs.json").read_bytes())),indent=2)+"\n"
    path=HERE/"results.json"
    if args.check:
        if path.read_text(encoding="utf-8") != payload:
            raise SystemExit("2006 stored results differ")
    else:
        path.write_text(payload,encoding="utf-8")
    print("2006",hashlib.sha256(payload.encode()).hexdigest()[:12])
