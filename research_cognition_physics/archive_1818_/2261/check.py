"""Track the same reaction as a source test and a finite-time thermal test."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE/"inputs.json").read_bytes())
LABELS = DATA["labels"]


def row(**terms):
    return [F(terms.get(key,0)) for key in LABELS]


def dot(left, right):
    return sum(a*b for a,b in zip(left,right))


def reduce_rows(rows):
    data = [list(r) for r in rows]
    lead = 0
    for column in range(len(LABELS)):
        found = next((i for i in range(lead,len(data)) if data[i][column]),None)
        if found is None:
            continue
        data[found],data[lead] = data[lead],data[found]
        data[lead] = [x/data[lead][column] for x in data[lead]]
        for i,r in enumerate(data):
            if i != lead and r[column]:
                data[i] = [x-r[column]*y for x,y in zip(r,data[lead])]
        lead += 1
    return data,lead


def run():
    weights = DATA["susceptibility_units_T2_over_6"]
    hyper = [F(x,6) for x in DATA["hypercharge_sixths"]]
    baryon = [F(x,3) for x in DATA["three_times_baryon_charge"]]
    right = row(e_R=1)
    flavour = []
    for left_name, right_name in (("L_e","e_R"),("L_mu","mu_R"),("L_tau","tau_R")):
        flavour.append([b/3-int(label in (left_name,right_name)) for b,label in zip(baryon,LABELS)])
    fast = [row(u=1,q=-1,H=-1),row(d=1,q=-1,H=1),
            row(mu_R=1,L_mu=-1,H=1),row(tau_R=1,L_tau=-1,H=1),
            row(q=9,L_e=1,L_mu=1,L_tau=1)]
    tagged = row(e_R=1,u=1,L_e=-1,q=-1)  # e_R+u_R -> L_e+q_L
    assert [reduce_rows(fast)[1], reduce_rows(fast+[tagged])[1]] == [5,6]
    charges = [hyper,*flavour,right]
    assert reduce_rows(charges)[1] == 5
    assert all(dot(eq,ch) == 0 for eq in fast for ch in charges)
    assert [dot(tagged,ch) for ch in charges] == [0,0,0,0,1]
    def population(ch):
        return [w*c for w,c in zip(weights,ch)]
    def state(fixed):
        targets = [0]*5+[0]+list(fixed)
        system = fast+[population(ch) for ch in charges]
        solved,rank = reduce_rows([r+[F(y)] for r,y in zip(system,targets)])
        assert rank == len(LABELS)
        values = [r[-1] for r in solved]
        assert all(dot(r,values)==b for r,b in zip(system,targets))
        return values
    B, A = [], []
    for i in range(4):
        v = state([int(i==j) for j in range(4)])
        B.append(dot(population(baryon),v))
        A.append(dot(tagged,v))
    susceptibility = 6*A[-1]
    assert susceptibility == F(DATA["reference_inverse_susceptibility_T2"])
    slope = B[-1]/A[-1]
    equilibrium = F(DATA["one_Higgs_three_generations_fast_limit"])
    assert [b-slope*a for b,a in zip(B,A)] == [equilibrium]*3+[0]
    delta = list(map(F,DATA["slow_example_delta_e_mu_tau_and_R"]))
    initial = state(delta)
    a0, b0 = dot(tagged,initial), dot(population(baryon),initial)
    # Hold the conserved flavour densities fixed, halve only the electron mismatch.
    req = -dot(A[:3],delta[:3])/A[-1]
    half = state(delta[:3]+[(delta[3]+req)/2])
    a1,b1 = dot(tagged,half),dot(population(baryon),half)
    assert a1 == a0/2 and b1 == b0/2
    # Independent numerical solve at a different flavour mixture.
    values = np.array([.0004,-.0001,.0002,.00005])
    mat = np.array(fast+[population(ch) for ch in charges],float)
    solved = np.linalg.solve(mat,np.r_[np.zeros(6),values])
    assert np.isclose(np.dot(np.array(population(baryon),float),solved),
                      float(equilibrium)*sum(values[:3])+float(slope)*np.dot(np.array(tagged,float),solved))
    # With two slow flavours and separately calibrated counts, the target only
    # needs the sum of two affinities. A pooled count can miss its leading term.
    mu_tag = row(mu_R=1,u=1,L_mu=-1,q=-1)
    fast_two = [r for i,r in enumerate(fast) if i!=2]
    matrix = fast_two+[population(ch) for ch in charges[:-1]]+[tagged,mu_tag]
    signed_odds = [F(501,500),F(999,1000)]
    rates = np.log(list(map(float,signed_odds)))
    second = np.linalg.solve(np.array(matrix,float),np.r_[np.zeros(8),rates])
    actual_b = np.dot(np.array(population(baryon),float),second)
    assert np.isclose(actual_b,float(slope)*sum(rates),rtol=1e-12,atol=1e-16)
    assert (signed_odds[0]+2*signed_odds[1])/3 == 1
    product_odds = signed_odds[0]*signed_odds[1]
    assert math.isclose(actual_b,float(slope)*math.log(float(product_odds)),abs_tol=1e-16)
    return {"odd_counter_dimensions_before_and_after":[5,4],
            "chemical_data_after_neutrality_before_and_after":[4,3],
            "B_coefficients_delta_e_mu_tau_R":list(map(str,B)),
            "tagged_log_odds_coefficients":list(map(str,A)),
            "B_minus_Beq_over_tagged_log_odds":str(slope),
            "converted_inverse_susceptibility":str(susceptibility),
            "B_eq_over_sum_delta_if_sum_nonzero":str(equilibrium),
            "two_slow_flavours_zero_deltas":{"unlabelled_ratio_with_reverse_weights_1_2":"1",
                    "independent_both_forward_over_both_reverse":str(product_odds),
                    "B_despite_zero_pooled_log_ratio":round(float(actual_b),14)},
            "zero_total_delta_example":{"R_eq":str(req),"B_initial":str(b0),"A_initial":str(a0),
                 "B_at_half_exposure":str(b1),"A_at_half_exposure":str(a1)},
            "finite_window_precision_from_abs_logodds_0p001":float(abs(slope)/1000)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    blob = (json.dumps(run(),indent=2)+"\n").encode()
    target = HERE/"results.json"
    if cli.parse_args().check:
        if json.loads(target.read_bytes()) != json.loads(blob):
            raise ValueError("Changed spectator and finite-exposure check")
    else:
        target.write_bytes(blob)
    print("2261 thermal and source ledgers",hashlib.sha256(blob).hexdigest()[:12])
