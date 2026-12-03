"""Signed electric fields on a five-column open ladder. No plots or fitted input."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TOP_Q, BOTTOM_Q = [0, -1, 1, 0, 1], [-1, 1, -1, 1, -1]


def field(top):
    prefix = np.cumsum(np.add(TOP_Q, BOTTOM_Q)).tolist()
    bottom = [p - t for p, t in zip(prefix, top)]
    x = [0, *top, 0]
    rung = [q - x[j+1] + x[j] for j, q in enumerate(TOP_Q)]
    b = [0, *bottom, 0]
    assert all(b[j+1] - b[j] - rung[j] == q for j,q in enumerate(BOTTOM_Q))
    return list(top), bottom, rung


def sectors(state):
    upper, lower, rungs = state
    return sum(a*a for a in upper + lower), sum(a*a for a in rungs)


def h(e):
    return 1 + min(abs(e), 2)


def monitored(U, a, d, ticks):
    state = np.zeros(len(U), dtype=complex)
    state[a] = 1
    hit = [0.]
    for _ in range(ticks):
        state = U @ state
        hit.append(abs(state[d])**2)
        state[d] = 0
    assert abs(np.vdot(state,state).real + sum(hit) - 1) < 1e-10
    return np.array(hit)


def returns(links, neutral=False, ticks=48):
    energies = [0] * 5 if neutral else [0., *(.5*np.cumsum([1-2*e for e in links]))]
    hops = [h(e) if neutral else (h(e)+h(e-1))/2 for e in links]
    H = np.diag(energies) + np.diag(hops,1) + np.diag(hops,-1)
    energies_H, vecs = np.linalg.eigh(H)
    U = (vecs * np.exp(-.5j*energies_H)) @ vecs.T
    assert np.linalg.norm(U @ U.conj().T - np.eye(len(U))) < 1e-12
    p, q = monitored(U,0,4,ticks), monitored(U,4,0,ticks)
    joint = np.convolve(p,q)
    distribution = [round(float(sum(joint[:n+1])),10) for n in (8,16,32,48)]
    return distribution, [float(x) for x in energies], hops


def run():
    match = field([0,-1,0,0])
    mid = field([0,0,0,0])
    one, two = field([0,0,-1,0]), field([0,0,1,0])
    assert [sum(sectors(f)) for f in (match,mid,one,two)] == [4,6,10,10]
    assert [h(x) for x in one[0]] == [h(x) for x in two[0]] == [1,1,2,1]
    assert sectors(one) == (3,7) and sectors(two) == (7,3)
    neutral,_,_ = returns(one[0], neutral=True)
    assert neutral == returns(two[0],neutral=True)[0]
    records = []
    for f in (one,two):
        probs, potentials, hops = returns(f[1])
        signed_upper_work = [1 - 2*e for e in f[0]]
        assert field([(1-w)//2 for w in signed_upper_work]) == f
        hx, vy = sectors(f)
        records.append({"upper":f[0],"lower":f[1],"vertical":f[2],
                        "squared_flux_horizontal_vertical":[hx,vy],
                        "initial_field_energy_in_Delta":31*(hx+vy),
                        "optional_upper_one_transfer_work_in_sigma": signed_upper_work,
                        "stretch_charge_in_Delta":1+hx,
                        "charged_site_potential_in_J":potentials,
                        "charged_hopping_in_J":hops,"charged_return_cdf":probs,
                        "timeout_48":round(1-probs[-1],10)})
    assert abs(records[1]["charged_return_cdf"][-1]-records[0]["charged_return_cdf"][-1]) > .01
    # No missed integer fields matching this observed energy and top readout.
    compatible = []
    for upper in itertools.product(range(-3,4),repeat=4):
        if [h(e) for e in upper] == [1,1,2,1] and sum(sectors(field(upper))) == 10:
            compatible.append(list(upper))
    assert compatible == [one[0],two[0]]
    main_pay = [(2**(17-d)-1)/(2**17-1) for d in (4,8)]
    main_joint = sum(p*rec["charged_return_cdf"][-1] for p,rec in zip(main_pay,records))/2
    return {"round":2595,"scope":"model forecast, all prepared and launched trials",
            "main_ticket_top_16_beta_delta_log2": {
                "payment_probability_by_preparation":[round(p,10) for p in main_pay],
                "probability_state_I_given_paid":round(main_pay[0]/sum(main_pay),10),
                "all_prepared_paid":round(sum(main_pay)/2,10),
                "all_prepared_paid_and_returned_48":round(main_joint,10),
                "returned_by_48_given_paid":round(2*main_joint/sum(main_pay),10)},
            "fixed_holes":[[0,0],[0,3]],"fixed_top_charges":TOP_Q,"fixed_lower_charges":BOTTOM_Q,
            "axes":"horizontal right, rung down; charge is flux out minus flux in",
            "J_in_Delta":64,"tau_in_hbar_over_J":.5,"times_in_ticks":[8,16,32,48],
            "common_upper_h":[1,1,2,1],"neutral_upper_return_cdf":neutral,
            "fixed_matching":match,"intermediate_field":mid,"matching_to_target_net_in_Delta":186,
            "states_compatible_with_entire_neutral_top_and_initial_total":records,
            "one_extra_read_upper_link_index":2}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    out=HERE/"independent_results.json"
    if parser.parse_args().check:
        if out.read_bytes()!=data:
            raise SystemExit("2595 independent mismatch")
    else:
        out.write_bytes(data)
    print("2595 independent PASS",hashlib.sha256(data).hexdigest()[:12])
