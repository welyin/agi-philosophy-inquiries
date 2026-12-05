"""Compile a common missing-slot rule and count descendants of one empty role."""
import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
ROLES = ("O","A","B","C")


def children(parent,flag):
    preferred = 1 << flag
    other = 3 ^ preferred
    add = preferred if not parent & preferred else other if not parent & other else 0
    return parent | add, add


def check_gate(birth, y, reference):
    old = reference["children"]
    identity=np.eye(2)
    one=np.eye(8)
    for role in range(4):
        assert list(children(role,0))==old[role]
        feasible=[]
        for left,right in product(range(4),repeat=2):
            new=left ^ role
            if (left & role)==role and new==right and new.bit_count()==int(role!=3):
                feasible.append((left,right))
        assert set(feasible)=={children(role,b) for b in (0,1)}
    def role_op(coeff,offset):
        matrix=np.zeros((8,8),complex)
        for t,val in enumerate(coeff):
            sl=slice(2*t,2*t+2)
            matrix[sl,sl]=offset*identity+val*y
        return matrix
    for flag in (0,1):
        embed=np.zeros((64,8),complex)
        for role in range(4):
            left,right=children(role,flag)
            assert left^right==role
            for i,j in product(range(2),repeat=2):
                embed[(left*2+i)*8+right*2+j,2*role:2*role+2]=birth[2*i+j]
        born=embed@embed.conj().T
        gate=np.block([[np.zeros((8,8)),embed.conj().T],[embed,np.eye(64)-born]])
        np.testing.assert_allclose(embed.conj().T@embed,one,atol=2e-13)
        np.testing.assert_allclose(gate.conj().T@gate,np.eye(72),atol=2e-13)
        for coeff,offset in ((reference["charge"],0),(reference["clock"],reference["one_blank_rest_energy"])):
            site=role_op(coeff,offset)
            parent=site+offset*one
            pair=np.kron(site,one)+np.kron(one,site)
            total=np.block([[parent,np.zeros((8,64))],[np.zeros((64,8)),pair]])
            np.testing.assert_allclose(gate@total,total@gate,atol=2e-13)
    return [list(map(lambda r:ROLES[r],children(t,0))) for t in range(4)]


def enumerate_tree(depth,flags):
    active={"":0}
    choices={}
    used=iter(flags)
    for _ in range(depth):
        nxt={}
        for address,parent in active.items():
            flag=next(used) if parent==0 else 0
            if parent==0:
                choices[address]=flag
            left,right=children(parent,flag)
            nxt[address+"L"]=left
            nxt[address+"R"]=right
        active=nxt
    assert next(used,None) is None
    return active,choices


def counts(depth):
    empty,double,single=1,0,0
    flags,common_delta=0,0
    for d in range(depth):
        assert 5*empty == 2**d+(4,-2,-4,2)[d%4]
        flags+=empty
        common_delta=-common_delta+2*empty
        empty,double,single=double,double+single,single+2*empty
    assert 5*empty==2**depth+(4,-2,-4,2)[depth%4]
    assert empty+single+double==2**depth
    return {"empty":empty,"both":double,"single":single,"genuine_empty_splits":flags,
            "fresh_expected_squared_label_count_difference":4*flags,
            "one_shared_orientation_squared_label_count_difference":common_delta**2,
            "shared_if_first_slot_preferred_A_B_counts":[(single+common_delta)//2,(single-common_delta)//2]}


def exact_hist(d):
    return {str(k):str(v) for k,v in sorted(d.items())}


def calculate(cfg):
    old=runpy.run_path(str(HERE/cfg["birth_and_real_first_window"]))
    birth,kraus=old["original"]()
    for b in (0,1):
        correction=np.linalg.matrix_power(old["J"].conj().T,b)
        np.testing.assert_allclose(correction@kraus[b],np.eye(2)/np.sqrt(2))
    ref=json.loads((HERE/cfg["old_reference_table"]).read_bytes())
    fixed=check_gate(birth,old["Y"],ref)
    heat=runpy.run_path(str(HERE/cfg["physical_heat_gate"]))
    thermal=heat["energy_gate"](5)
    depth=cfg["primary_depth"]
    k=counts(depth)["genuine_empty_splits"]
    left,right=cfg["two_named_empty_parents"]
    weights=cfg["optional_positive_tag_activation_in_work_units"]
    report={}
    marginals={}
    for law in ("fresh","shared"):
        flag_bits=k if law=="fresh" else 1
        weight=F(1,2**flag_bits)
        address_laws={}
        masks=Counter(); cost=Counter(); a_counts=Counter()
        differs=all_present=mean_heat=delta_sq=F(0)
        for word in product((0,1),repeat=flag_bits):
            nodes,choices=enumerate_tree(depth,word if law=="fresh" else word*k)
            counts_at=Counter(nodes.values())
            assert counts_at[0]==4 and counts_at[3]==6
            for addr,role in nodes.items():
                address_laws.setdefault(addr,Counter())[role]+=weight
            f,g=choices[left],choices[right]
            differs+=weight*int(f!=g)
            all_present+=weight*int(len(counts_at)==4)
            a_counts[counts_at[1]]+=weight
            delta_sq+=weight*(counts_at[1]-counts_at[2])**2
            activated=[counts_at[v]+counts_at[3] for v in (1,2)]
            masks[sum(activated)]+=weight
            cost[sum(v*w for v,w in zip(activated,weights))]+=weight
            for r,prob in enumerate((F(9,16),F(3,16),F(3,16),F(1,16))):
                initial=np.ravel_multi_index(((f-g)%3,r,2),(4,4,5))
                _,after,power=np.unravel_index(np.argmax(thermal[:,initial]),(4,4,5))
                net=int(heat["H"][after]-heat["H"][r])
                assert net==2-power
                mean_heat+=weight*prob*net
        marginals[law]=address_laws
        report[law]={"two_address_disagreement":str(differs),"all_four_roles_simultaneous":str(all_present),
                     "A_count_histogram":exact_hist(a_counts),"unsigned_tag_count_histogram":exact_hist(masks),
                     "positive_activation_cost_histogram":exact_hist(cost),"mean_heat_received_gaps":str(mean_heat),
                     "squared_A_minus_B_mean":str(delta_sq)}
    assert marginals["fresh"]==marginals["shared"]
    assert report["fresh"]["all_four_roles_simultaneous"]=="3/4"
    assert report["fresh"]["squared_A_minus_B_mean"]=="12"
    assert report["shared"]["squared_A_minus_B_mean"]=="4"
    e=F(cfg["example_role_readout_error_per_parent"])
    return {"fixed_first_slot_children":fixed,"dimension_of_ready_and_active_gate_per_selector":72,
        "gate_and_partner_check":"operator identity on full input and commutes with both total generators",
        "matched_named_single_leaf_marginals_at_depth_four":len(marginals["fresh"]),
        "depth_four":report,"tree_counts":{str(d):counts(d) for d in (depth,*cfg["further_depths"])},
        "per_branch_readout_error_budget":str(e),"per_model_disagreement_systematic_budget":str(2*e),
        "minimum_gap_between_two_error_windows":str(F(1,2)-4*e)}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    payload=json.dumps(calculate(json.loads((HERE/"inputs.json").read_bytes())),indent=2)+"\n"
    target=HERE/"results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=payload:
            raise SystemExit("2004 role generation changed")
    else:
        target.write_text(payload,encoding="utf-8")
    print("2004",sha256(payload.encode()).hexdigest()[:12])
