"""Paid orbital writing checked against an independent spin-pair comparison."""
import argparse
from fractions import Fraction as F
from itertools import product
import hashlib
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
Q=F(1,5)


def site(word,clicked):
    # n is the atomic orbital, m the separate equal-gap store, initially 1.
    return (1,word) if clicked else (word,1)


def site_unitary(clicked,with_phase):
    # Basis n,m,spin. The direction-sensitive phase is active only on a spent input.
    w=np.zeros((8,8))
    for n,m,s in product((0,1),repeat=3):
        y,m_out=(m,n) if clicked else (n,m)
        factor=-1 if clicked and with_phase and y and not m_out and s else 1
        w[4*y+2*m_out+s,4*n+2*m+s]=factor
    total=np.diag([n+m for n,m,s in product((0,1),repeat=3)])
    assert np.allclose(w.T@w,np.eye(8)) and np.allclose(w@total,total@w)
    return w


def rational(a):
    value=F(float(np.real_if_close(a))).limit_denominator(1000000)
    assert abs(float(value)-a)<1e-12
    return value


def four_page_outputs(q):
    S=np.array([0,1,-1,0])/sqrt(2)
    identity=np.eye(8)
    totals={}
    visible=[]
    for competitor in (False,True):
        both=f_spin=joint=mean_pay=F(0)
        table={}
        for b in product((0,1),repeat=2):
            gate=np.kron(site_unitary(b[0],competitor),site_unitary(b[1],competitor))
            for z in product((0,1),repeat=2):
                weight=q**sum(z)*(1-q)**(2-sum(z))/4
                y,m=zip(*(site(n,cmd) for n,cmd in zip(z,b)))
                record=b+tuple(y)+tuple(m)
                table[record]=table.get(record,F(0))+weight
                source=sum(S[2*i+j]*np.kron(identity[4*z[0]+2+i],identity[4*z[1]+2+j])
                           for i,j in product((0,1),repeat=2))
                out=(gate@source).reshape(4,2,4,2)
                selected=out[2*y[0]+m[0],:,2*y[1]+m[1],:].reshape(4)
                assert np.allclose(np.vdot(selected,selected),1)
                fidelity=rational(abs(S@selected)**2)
                expected=1 if not competitor or m[0]==m[1] else 0
                assert fidelity==expected
                good=int(tuple(y)==b)
                both+=weight*good
                mean_pay+=weight*(1-m[0])
                f_spin+=weight*fidelity
                joint+=weight*good*fidelity
        visible.append(table)
        assert sum(table.values())==1
        totals["conditional_phase" if competitor else "spin_independent"]={
            "both_facts_correct":str(both),"singlet_echo":str(f_spin),
            "both_facts_correct_and_singlet_echo":str(joint),
            "mean_half_gap_quanta_paid_per_station":str(mean_pay)}
    assert visible[0]==visible[1]
    return totals


def compare_copies():
    v=np.array([0,1,-1,0])/sqrt(2)
    t=np.kron(np.diag([1,-1]),np.eye(2))@v
    singlet=np.outer(v,v)
    effects=(singlet,np.eye(4)-singlet)
    rows=[]
    for s in (v,t):
        four=np.kron(v,s).reshape(2,2,2,2).transpose(0,2,1,3).reshape(16)
        rows.append([str(rational(four @ np.kron(a,b) @ four)) for a,b in product(effects,repeat=2)])
    assert rows==[["1/4","0","0","3/4"],["0","1/4","1/4","1/2"]]
    return rows


def run():
    cfg=json.loads((HERE.parent/"2095"/"inputs.json").read_bytes())
    gap=F(str(cfg["tagged_kinetic"]))-F(str(cfg["low_kinetic"]))
    stock=json.loads((HERE.parent/"2096"/"results.json").read_bytes())
    assert gap==F(5,2)
    for q,r0,r1 in product((F(0),Q,F(1,2)),(F(0),F(1,3),F(1)),(F(0),F(1,4),F(1))):
        py=[q+(1-q)*r for r in (r0,r1)]
        paid=[(1-q)*r*gap/2 for r in (r0,r1)]
        guess=(max(py)+max(1-x for x in py))/2
        assert guess==F(1,2)+abs(paid[1]-paid[0])/gap
        if q>0:
            assert all((p in (0,1))==(r==0) for r,p in zip((r0,r1),[(1-q)*r0,(1-q)*r1]))
    joint=four_page_outputs(Q)
    assert joint["conditional_phase"]["both_facts_correct_and_singlet_echo"]=="41/100"
    comparisons=compare_copies()
    raw_rates={}
    for name in ("fixed_kinetic_offsets","enabled_two_packet_kinetic_exchange"):
        ready=F(stock[name]["kinetic_high_count_0_1_2_from_two_meters"][2])
        raw_rates[name]=str(ready**2*(1-Q)**4/4)
    return {"trial_hot_fraction":str(Q),"half_gap_in_J":str(gap/2),
            "single_bit_optimal_energy_readout":str(1-Q/2),
            "uniform_independent_instruction_joint":joint,
            "four_cold_challenge_spin_comparison_SS_ST_TS_TT":comparisons,
            "cold_four_input_eligibility_given_two_ready":str((1-Q)**4),
            "cold_gate_and_both_fullgap_receipts_ideal_given_two_ready":str((1-Q)**4/4),
            "two_independent_raw_quadruplets_ideal_cold_gate_and_both_receipts":raw_rates}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2)+"\n").encode()
    filepath=HERE/"independent_results.json"
    if parser.parse_args().check:
        if data!=filepath.read_bytes():
            raise SystemExit("2109 independent orbital/spin verification changed")
    else:
        filepath.write_bytes(data)
    print("2109 independent orbital/spin verification",hashlib.sha256(data).hexdigest()[:12])
