"""Mutual information and thermometer histories for two actual seven-state shells."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_bytes())
OUT = HERE/"results.json"
SIGN = np.array([-1.]*2+[1.]*5)
Q = 2/7
TAU = np.diag([1-Q,Q])


def close(actual, expected):
    np.testing.assert_allclose(actual,expected,rtol=0,atol=4e-11)


def entropy(matrix):
    vals = np.linalg.eigvalsh(matrix)
    assert vals.min()>-1e-11
    keep = vals[vals>1e-13]
    return -float(keep@np.log(keep))


def holevo(states, weights):
    return entropy(sum(p*s for p,s in zip(weights,states))) - sum(
        p*entropy(s) for p,s in zip(weights,states))


def info(c):
    return sum((1+s*c)*math.log1p(s*c)/2 for s in (-1,1) if 1+s*c>0)


def compact(rows):
    return {k:round(float(v),10)+0. for k,v in rows.items()}


def calculate(c, gamma, legs, contact, geo, sigma, hidden=0):
    area = geo["old_total_area"]
    six = np.mean(geo["per_label_measured_six_area"])
    close(six,1.5*area)
    probs = np.diag(sigma)
    # Retain A's complete micro-identity in the calculation; public X_A may reveal less.
    old = np.outer(probs,probs)*(1+c*np.outer(SIGN,SIGN))
    shape = np.array([1,-1,0,0,0,0,0])
    old += hidden*np.outer(shape,shape)
    assert old.min()>=-1e-15
    close(old.sum(axis=0),probs)
    in_states = [np.diag(row/p) for row,p in zip(old,probs)]
    angle = math.asin(math.sqrt(gamma))
    family = [contact(v,angle) for v in legs]
    by_label = [[u@np.kron(s,TAU)@u.conj().T for s in in_states] for u in family]
    avg = np.mean(by_label,axis=0)
    for conditional in by_label:
        close(sum(p*s for p,s in zip(probs,conditional)),np.kron(sigma,TAU))
    bstate = [np.trace(s.reshape(7,2,7,2),axis1=1,axis2=3) for s in avg]
    rstate = [np.trace(s.reshape(7,2,7,2),axis1=0,axis2=2) for s in avg]
    initial_info = holevo(in_states,probs)
    final_info = holevo(bstate,probs)
    pair_info = holevo(avg,probs)
    whole_info = np.mean([holevo(states,probs) for states in by_label])
    close(initial_info,whole_info)
    bout = np.array([np.diag(s).real@SIGN for s in bstate])
    rout = np.array([s[1,1].real for s in rstate])
    close(probs@bout,0)
    close(probs@rout,Q)
    c_end = (probs*SIGN)@bout
    w = (probs*SIGN)@(rout-Q)
    r = 2*gamma/7
    close([c_end,w,c_end+2*w],[(1-2*r)*c,r*c,c])
    public = np.zeros((2,2,2))
    for i,s in enumerate(avg):
        diag = np.diag(s).real.reshape(7,2)
        for j in range(7):
            public[int(SIGN[i]>0),int(SIGN[j]>0)] += probs[i]*diag[j]
    area_mean = area*(5+SIGN)/4
    area_b = area*(5+bout)/4
    cov_b = (probs*(area_mean-1.25*area))@(area_b-1.25*area)
    cov_r = (probs*(area_mean-1.25*area))@(rout-Q)
    close([16*cov_b/area**2,4*cov_r/area],[c_end,w])
    if hidden==0:
        for z,matrix in zip(SIGN,bstate):
            close(matrix,sigma*(1+c_end*z*SIGN))
        close([initial_info,final_info],[info(c),info(c_end)])
    assert abs((whole_info-pair_info)+(pair_info-final_info)-(initial_info-final_info))<2e-11
    assert min(pair_info-final_info,whole_info-pair_info)>-1e-11
    result = compact({"initial_c":c,"final_c":c_end,"initial_c_recovered":c_end+2*w,
        "mean_thermal_qubit_energy_change_in_gaps":probs@rout-Q,"r":r,
        "geom_area_AB_covariance":cov_b,"geom_area_A_thermal_excitation_covariance":cov_r,
        "both_shells_entropy_gain_nats":initial_info-final_info,"thermometer_output_I_A_R":holevo(rstate,probs),
        "I_A_R_given_B_after_discarding_label":pair_info-final_info,
        "I_A_label_given_B_R":whole_info-pair_info})
    if hidden==0:
        result["linear_gain_per_flip_probability_at_r0"] = round(2*c*math.atanh(c),10)
    return result, public


def run():
    old=runpy.run_path(str(HERE/CFG["boundary"]))
    original=runpy.run_path(str(old["HERE"]/old["INPUTS"]["previous_boundary_code"]))
    family = old["embed_pairs"](original)
    legs = [v for pair,v in family.items() if 0 in pair]
    assert len(legs)==5
    close(sum(v@v.conj().T for v in legs)/5,.4*np.eye(5))
    field = json.loads((HERE/CFG["field_reference"]).read_bytes())
    sigma = np.diag([float(Fraction(x)) for x in field["boundary_probabilities_per_internal_state"]])
    geo = json.loads((HERE/CFG["clock_geometry"]).read_bytes())
    birth = runpy.run_path(str(HERE/CFG["birth"]))
    _,ks = birth["original"]()
    for k in ks:
        close(k.conj().T@k,np.eye(2)/2)
    rows=[]
    for c,g in CFG["histories"]:
        values,_=calculate(c,g,legs,old["contact"],geo,sigma)
        rows.append(values)
    close(rows[-1]["final_c"],rows[-2]["final_c"])
    assert rows[-1]["geom_area_A_thermal_excitation_covariance"] != rows[-2]["geom_area_A_thermal_excitation_covariance"]
    fast,public = calculate(0,.5,legs,old["contact"],geo,sigma,hidden=CFG["hidden_four_shape_entry_amplitude"])
    plain,baseline = calculate(0,.5,legs,old["contact"],geo,sigma)
    close(public,baseline)
    assert fast["both_shells_entropy_gain_nats"]>plain["both_shells_entropy_gain_nats"]+.001
    return {"histories":rows,"hidden_four_shape_same_full_public_table":fast,
            "public_A_B_R_probabilities_hidden_and_plain":np.round(public,12).tolist()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result=run()
    if parser.parse_args().check:
        if result != json.loads(OUT.read_bytes()):
            raise SystemExit("1854 results differ")
    else:
        with OUT.open("x",encoding="utf8",newline="\n") as stream:
            stream.write(json.dumps(result,indent=2)+"\n")
    print("1854 PASS",hashlib.sha256(OUT.read_bytes()).hexdigest()[:12])
