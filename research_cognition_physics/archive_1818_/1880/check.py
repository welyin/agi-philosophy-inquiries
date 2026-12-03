"""Exact mod-three local Gauss gates for two bracketings of the original binary seed."""

import argparse
import hashlib
import itertools
import json
import math
import runpy
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
EMPTY = None
M = 3


def allclose(a, b):
    np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)


def original_seed():
    path = (HERE / CFG["seed_code"]).resolve()
    sys.path.insert(0, str(path.parent))
    try:
        module = runpy.run_path(str(path))
    finally:
        sys.path.pop(0)
    E = module["ENCODE"]
    z = module["Z"]
    for sign in (1, -1):
        ket = np.array([1, 1j*sign])/math.sqrt(2)
        allclose(E @ ket, np.kron(ket, ket.conj()))
    vleft = np.kron(E, np.eye(2)) @ E
    vright = np.kron(np.eye(2), E) @ E
    z_last = np.kron(np.eye(4), z)
    allclose(vleft, z_last @ vright)
    allclose(vleft.T @ vright, np.zeros((2, 2)))
    allclose(vleft.T @ vleft, np.eye(2))
    return vleft


def charge(site):
    return 0 if site is EMPTY else site[0]


def dressing(side, model):
    # Key = center state, neighbor state, physical electric flux, neutral tag, battery.
    # Signs +/- here are neutral Y-basis data, unrelated to the Z3 charge.
    orient = -1 if side == "A" else 1
    matrix = {}
    pairs = 0
    for c,t,s,e,n,w in itertools.product(range(3),range(3),(1,-1),range(3),range(3),
                                         range(CFG["battery_max"] + 1)):
        if model == "charged" and c != t:
            continue
        inp = ((c,t,s), EMPTY, e, n, w)
        q_center, q_child = ((-c)%M, (-c)%M) if model == "charged" else (c,0)
        enew, nnew = ((e + orient*t)%M, n) if model == "charged" else (e, (n+orient*t)%M)
        delta = (CFG["matter_cost_per_activation"] +
                 CFG["cost_per_nonzero_electric_or_neutral_link"] *
                 (int(enew!=0)+int(nnew!=0)-int(e!=0)-int(n!=0)))
        wnew = w - delta
        if not 0 <= wnew <= CFG["battery_max"]:
            continue
        # On B->A pre-flip the neutral datum so the ordered children are (A,B).
        on_center = s if side == "C" else -s
        out = ((q_center,(-t)%M,on_center),(q_child,(-t)%M,-on_center),enew,nnew,wnew)
        assert (q_center - c - orient*(enew-e)) % M == 0
        assert (q_child + orient*(enew-e)) % M == 0
        assert inp not in matrix and out not in matrix
        matrix[inp], matrix[out] = out, inp
        pairs += 1
    for x,y in matrix.items():
        assert matrix[y] == x
    return matrix, pairs


def initial(q, s):
    # A,B,C, E_AB,E_BC,E_BD, neutral_AB,neutral_BC, battery. Static D carries -q.
    return (EMPTY,(q,q,s),EMPTY,0,0,q,0,0,CFG["battery_initial"])


def conserved(state):
    a,b,c,u,v,f,tu,tv,w = state
    gauss = ((charge(a)-u)%M, (charge(b)-v-f+u)%M, (charge(c)+v)%M)
    energy = ((int(a is not EMPTY)+int(b is not EMPTY)+int(c is not EMPTY))
              *CFG["matter_cost_per_activation"] + w +
              sum(int(k!=0) for k in (u,v,f,tu,tv))*CFG["cost_per_nonzero_electric_or_neutral_link"])
    return gauss, energy


def gate(state, side, tables):
    i, j, k = (0, 3, 6) if side == "A" else (2, 4, 7)
    inp = state[1], state[i], state[j], state[k], state[8]
    updated = list(state)
    updated[1],updated[i],updated[j],updated[k],updated[8] = tables[side].get(inp,inp)
    updated = tuple(updated)
    assert conserved(state) == conserved(updated)
    return updated


def history(state, sequence, tables):
    for side in sequence:
        state = gate(state, side, tables)
    return state


def align_neutral_right(state):
    # Three independently calibrated neutral operations; they never move a gauge charge.
    a,b,c,u,v,f,tu,tv,w = state
    a = (a[0], (-a[1])%M, a[2])
    c = (c[0], (-c[1])%M, -c[2])
    return a,b,c,u,v,f,(-tu)%M,(-tv)%M,w


def verify():
    vleft = original_seed()
    rules, sizes = {}, {}
    for model in ("charged","ledger"):
        items = {side: dressing(side,model) for side in ("A","C")}
        rules[model] = {side: item[0] for side,item in items.items()}
        sizes[model] = {side: item[1] for side,item in items.items()}
    rows = []
    for q,s in itertools.product(CFG["root_flux_values_tested"],(1,-1)):
        start = initial(q,s)
        for label in ("left_history","right_history"):
            order = CFG[label]
            ch, led = [history(start,order,rules[m]) for m in ("charged","ledger")]
            for m, out in (("charged",ch),("ledger",led)):
                assert history(out,order[::-1],rules[m]) == start
                assert conserved(out)[0] == (0,0,0)
                assert all(site is not None for site in out[:3])
            assert [x[1:] for x in ch[:3]] == [x[1:] for x in led[:3]]
            assert ch[8] == led[8] and ch[3:5] == led[6:8] and ch[6:8] == led[3:5]
            assert ch[3] == ch[4] == (q if label=="left_history" else -q)%M
            if s == 1:
                rows.append({"q":q, "history":label.split("_")[0], "charged_site_Q":[x[0] for x in ch[:3]],
                             "ledger_site_Q":[x[0] for x in led[:3]], "electric_AB_BC":list(ch[3:5]),
                             "ledger_electric_AB_BC":list(led[3:5]), "battery_final":ch[8],
                             "signed_cut_equals_reference":ch[3]==ch[5]})
        l = history(start,CFG["left_history"],rules["charged"])
        r = history(start,CFG["right_history"],rules["charged"])
        for model in rules:
            physical_left = history(start,CFG["left_history"],rules[model])
            aligned_right = align_neutral_right(history(start,CFG["right_history"],rules[model]))
            assert conserved(aligned_right) == conserved(physical_left)
            assert (physical_left == aligned_right) == (model=="ledger" or q==0)
            assert [a[1:] for a in physical_left[:3]] == [a[1:] for a in aligned_right[:3]]
            assert physical_left[5:] == aligned_right[5:]
        assert history(history(r,CFG["right_history"][::-1],rules["charged"]),
                       CFG["left_history"],rules["charged"]) == l

    # Do not pretend a raw flux measurement protects a superposed +/- triality.
    # Columns are joint q,unrestricted neutral data. Output factors separate signed
    # cut u, compensation f, and neutral data; this is the reachable subspace.
    embeddings = []
    for order_sign in (1,-1):
        emb = np.zeros((3*3*8,4), dtype=complex)
        for idx,q in enumerate((1,2)):
            for bit in range(2):
                offset = 8*(3*((order_sign*q)%M)+q)
                emb[offset:offset+8,2*idx+bit] = vleft[:,bit]
        comp = np.kron(np.diag([int(u==f) for u in range(3) for f in range(3)]),np.eye(8))
        allclose(emb.conj().T@emb,np.eye(4))
        allclose(comp@emb,(1 if order_sign==1 else 0)*emb)
        embeddings.append(emb)
    allclose(embeddings[0].conj().T@embeddings[1],np.zeros((4,4)))
    kappa = CFG["record_overlap_example"]
    return {"local_orthogonal_pairs_in_involutions":sizes, "histories":rows,
            "data_return_and_cut_certified_columns_with_both_unknown_nonzero_charges":4,
            "raw_flux_TV_for_uniform_unknown_charge":0,
            "relative_cut_TV_between_histories_any_nonzero_charge":1,
            "charged_route_plus_probability_after_all_neutral_corrections":
                float((1+(np.trace(embeddings[0].conj().T@embeddings[1])/4).real)/2),
            "ledger_route_plus_probability_after_all_neutral_corrections":1,
            "refocused_probability_if_no_permanent_branch_record":1,
            "refocused_probability_if_orthogonal_record_remains":0.5,
            "refocused_plus_probability_for_real_example_overlap":(1+kappa)/2}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    output=verify()
    dest=HERE/"results.json"
    if args.check:
        if output != json.loads(dest.read_bytes()):
            raise SystemExit("Recomputed local Gauss/logic report differs")
        print("1880 verified",hashlib.sha256(json.dumps(output,sort_keys=True).encode()).hexdigest()[:12])
    else:
        dest.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
