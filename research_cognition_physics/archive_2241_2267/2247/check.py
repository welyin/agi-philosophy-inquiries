"""Trace one paid sibling pair; test dimension, faithful-state and hidden-record bounds."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE/"inputs.json").read_bytes())
PREV = json.loads((HERE/DATA["previous"]).read_bytes())
STOCK = json.loads((HERE/"../../archive_2198_2240/2225/inputs.json").read_bytes())
LEVEL = STOCK["matter_levels"]
HEAT = F(*PREV["thermal_sine_squared"])
LOW = set(PREV["thermal_pair_low_levels"])
HIGH = {x+3 for x in LOW}


def show(x):
    return float(format(float(x),".12g"))


def weight(top, ratio, n):
    r = F(*ratio)
    return r**n/sum(r**i for i in range(top+1))


def propagate(q_sector, first_matches, heat_on):
    early_target = q_sector == 1
    first_early = early_target if first_matches else not early_target
    inp = DATA["branches"]["positive_Q_early" if early_target else "negative_Q_late"]
    w0,h0 = inp["initial_work"],inp["initial_receiver"]
    initial_total = 2*LEVEL["A_parent"]+w0+h0
    assert initial_total == 31
    def move(w,h,j,early,charge_cost):
        loc = LEVEL["A_daughter"] if early else LEVEL["A_parent"]
        if early:
            h += LEVEL["A_parent"] - loc
        k = 2 if (early == (q_sector == 1)) else -1
        end = LEVEL["B_daughter"] if early else LEVEL["B_parent"]
        debit = end-loc + (j+k)**2-j*j + charge_cost
        if w < debit:
            return False,w,h,j,loc
        if not early:
            h += end-LEVEL["B_daughter"]
        return True,w-debit,h,j+k,LEVEL["B_daughter"]

    ok,w,h,j,energy = move(w0,h0,0,first_early,2)
    assert ok and w+h+j*j+2+energy+LEVEL["A_parent"] == initial_total
    midpoint = [w,h,j,2]
    if first_matches:
        assert midpoint == [0,8,2,2]
    can_jump = (abs(j)==2 and h in LOW) or (abs(j)==1 and h in HIGH)
    hit = HEAT if heat_on and can_jump else F()
    paths = []
    for jump,p in ((True,hit),(False,1-hit)):
        if p == 0:
            continue
        new_h,new_j = h,j
        if jump:
            new_h += 3 if abs(j)==2 else -3
            new_j = (1 if j>0 else -1)*(1 if abs(j)==2 else 2)
        assert new_h + new_j**2 == h+j*j
        ok,wf,hf,jf,mf = move(w,new_h,new_j,not first_early,-2)
        storage = 0 if ok else 2
        assert wf+hf+jf*jf+storage+mf+energy == initial_total
        paths.append({"probability":show(p),"heat":new_h-h,"delivered":ok,
                      "W_H_j_storage_after_attempt":[wf,hf,jf,storage]})
    return midpoint,paths


def mathematical_checks():
    # Columns of a midpoint contraction. With one low mode a balanced filter
    # has squared singular value 1; keeping the route in a true second slot lifts the rank.
    contracted = [[1/sqrt(2),1/sqrt(2)]]
    with_record = [[1,0],[0,1]]
    for matrix, expected in ((contracted,(.5,.5)),(with_record,(1,1))):
        norms = [sum(row[i]**2 for row in matrix) for i in (0,1)]
        assert all(abs(x-y)<1e-13 for x,y in zip(norms,expected))
        for i,row in enumerate(matrix):
            for j,other in enumerate(matrix):
                assert abs(sum(x*y for x,y in zip(row,other)) - (i==j)) < 1e-13
    # Q = diag(1,-1); let a = S12|Q+> = (-1/2, sqrt(3)/2).
    # The orthogonal projector onto a_perp does not commute with Q.
    a = (-.5,sqrt(3)/2)
    t = (-a[1],a[0])
    projector = [[t[i]*t[j] for j in range(2)] for i in range(2)]
    assert abs(sum(a[i]*t[i] for i in range(2))) < 1e-15
    commutator_norm = 2*abs(projector[0][1])
    assert abs(commutator_norm-sqrt(3)/2) < 1e-14
    d_plus = [[2*(i==j)+projector[i][j] for j in range(2)] for i in range(2)]
    d_minus = [[2*(i==j)-projector[i][j] for j in range(2)] for i in range(2)]
    for i in range(2):
        assert abs(sum(d_plus[i][j]*a[j] for j in range(2))-2*a[i]) < 1e-14
        assert abs(sum(d_minus[i][j]*a[j] for j in range(2))-2*a[i]) < 1e-14
        for j in range(2):
            assert abs(d_plus[i][j]+d_minus[i][j]-4*(i==j)) < 1e-14
    e = DATA["poststate_Q_error_example"]
    # Two pure Bloch vectors with opposite z expectation and equal positive x.
    z = 1-2*e
    x = sqrt(1-z*z)
    min_post = (1-x)/2
    assert abs(min_post-(.5-sqrt(e*(1-e)))) < 1e-15
    margin,eps = DATA["budget_margin_Delta"],DATA["sum_bias_Delta"]
    ceiling = 2+margin
    floor = ceiling-(2*margin+eps)/.5
    # Saturation with I/2 ensembles, only one deficient eigenvalue.
    assert abs((floor+ceiling)/2+ceiling-(4-eps)) < 1e-14
    return {"rank_one_single_K_balanced_success_each":.5,
            "success_each_when_orthogonal_hidden_bit_kept":1,
            "D_plus_spectrum":[2,3],"D_minus_spectrum":[1,2],
            "counterexample_commutator_norm":show(commutator_norm),
            "known_Q_check_error":e,"sharp_minimum_eigenweight":show(min_post),
            "finite_I_over_2_individual_spectrum_interval":[show(floor),show(ceiling)]}


def run():
    output = {"mathematical_checks":mathematical_checks(),"preparations":{}}
    for name,inp in DATA["branches"].items():
        q = inp["Q"]
        w,h = inp["initial_work"],inp["initial_receiver"]
        source = F(1,3)*(F(3,4) if q==-1 else 1)*F(1,2)
        full = source*weight(STOCK["work_top"],STOCK["gibbs_ratio_work"],w)*weight(
            STOCK["radiation_top"],STOCK["gibbs_ratio_radiation"],h)
        row = {"eight_leaf_filter_and_zero_rotor":show(source),
               "with_exact_two_independent_Gibbs_stock_levels":show(full)}
        summary = []
        for match in (True,False):
            mid,paths = propagate(q,match,True)
            _,off = propagate(q,match,False)
            assert len(off)==1 and off[0]["delivered"]
            delivered = sum(p["probability"] for p in paths if p["delivered"])
            combined = sum(p["probability"] for p in paths if p["delivered"] and p["heat"]==3)
            summary.append((delivered,combined))
            row["known_first_charge" if match else "opposite_charge_same_wiring"] = {
                "midpoint_W_H_j_storage":mid,"contact_on":paths,"contact_off":off}
        row["fair_first_charge_total_delivery_and_joint_plus_three"] = [
            (summary[0][i]+summary[1][i])/2 for i in range(2)]
        assert summary[0] == ((.25,0) if q==1 else (1,.75))
        output["preparations"][name] = row
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data = (json.dumps(run(),indent=2)+"\n").encode()
    path = HERE/"results.json"
    if parser.parse_args().check:
        if json.loads(path.read_bytes()) != json.loads(data):
            raise SystemExit("2247 replay mismatch")
    else:
        path.write_bytes(data)
    print("2247 midpoint",hashlib.sha256(data).hexdigest()[:12])
