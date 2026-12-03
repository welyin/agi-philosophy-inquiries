"""Opposed calibrated moving counters with a scored original singlet partner."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"independent_results.json"
I=np.eye(2)
Z=np.array([[1,0],[0,-1]])
sing=np.array([0.,1.,-1.,0.])/math.sqrt(2)
GAIN=np.array([.31,.68])
PART=np.array([.56,.93])
OUTGAIN=(.37,.63)


def cross(rows):
    return math.tanh((math.log(rows[0,0])+math.log(rows[1,1])
        -math.log(rows[0,1])-math.log(rows[1,0]))/4)


def rounded(x):
    return float(f"{x:.11g}")


def run(a,b,c,v):
    source=c*np.outer(sing,sing)+(1-c)*np.eye(4)/4
    gamma=1/math.sqrt(1-v*v)
    tables=[]
    contrasts=[]
    for ix,(ar,br) in enumerate(((a,b),(1-a,-b))):
        rows=np.zeros((2,2))
        for ie,eta in enumerate((1,-1)):
            current=gamma*(ar*I-eta*v*br*Z)
            for ispin,s in enumerate((1,-1)):
                partner=(I+s*Z)/2
                joint=np.trace(source@np.kron(current,partner))
                expect=gamma*(ar+eta*s*v*br*c)/2
                assert np.isclose(joint,expect)
                rows[ie,ispin]=joint*OUTGAIN[ix]*GAIN[ie]*PART[ispin]
        obs=cross(rows)
        assert np.isclose(obs,v*br*c/ar)
        # Uniform-spin current with a joint event selection reproduces every cell.
        brless=np.outer(GAIN,PART)*OUTGAIN[ix]*gamma*ar/2
        interactions=np.array([[1+obs,1-obs],[1-obs,1+obs]])/(1+abs(obs))
        assert np.allclose(brless*(1+abs(obs))*interactions,rows)
        assert np.max(interactions)<=1+1e-14
        tables.append(rows.round(10).tolist())
        contrasts.append(obs)
    da,db=map(abs,contrasts)
    inferred=db/(da+db)
    product=da*db/(v*(da+db))
    assert np.isclose(inferred,a) and np.isclose(product,b*c)
    return {"v_over_c":v,"example_launch_probabilities_in_four_settings":tables,
            "signed_raw_cross_contrasts":[rounded(x) for x in contrasts],
            "recovered_a":rounded(inferred),"recovered_abs_b_times_C":rounded(product),
            "identified_abs_b_interval_without_C":[rounded(product),rounded(min(a,1-a))],
            "minimum_internal_visibility":rounded(product/min(a,1-a))}


def compute():
    first=run(.4,.3,.8,.6)
    second=run(.4,.3,.8,.8)
    endpoints=[run(.4,.24,1.,.6),run(.4,.4,.6,.6)]
    for row in endpoints:
        assert row["example_launch_probabilities_in_four_settings"]==first["example_launch_probabilities_in_four_settings"]
    zero=[.5*.4/math.sqrt(1-.6**2)]*2
    fixed=.5
    checks=[]
    for eps in (.02,.1):
        d0,d1=.6,.6*(1-eps)
        a=d1/(d0+d1)
        gap=abs(a-.5)
        assert np.isclose(gap,eps/(2*(2-eps)))
        assert np.isclose(run(.5,.5*(1-eps),1.,.6)["recovered_abs_b_times_C"],(1-eps)/2)
        checks.append({"epsilon":eps,"branch_weight_distance_bound":rounded(gap),
                      "b_magnitude_lower":(1-eps)/2,"visibility_lower":1-eps})
    delta=.01
    return {"round":2541,"conditional_model_examples":[first,second],
            "same_data_distinct_b_and_visibility":[[.24,1.],[.4,.6]],
            "saturation_certificates":checks,
            "example_intrinsic_A_each_unpolarized_partner_outcome_at_v_06":zero,
            "raw_joint_context_log_error_per_cell":delta,
            "allowed_true_A_cross_contrast_if_observed_036":[
                rounded(math.tanh(math.atanh(.36)+sgn*delta)) for sgn in (-1,1)],
            "two_packet_detector_delay_deltaE_d_over_hbar_at_darkness":rounded(math.pi/2),
            "weighted_interference_visibility_at_darkness":rounded(abs(math.cos(math.pi/2)))}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    verify=ap.parse_args().check
    body=json.dumps(compute(),sort_keys=True,ensure_ascii=False,indent=2)+"\n"
    if verify:
        if OUT.read_text(encoding="utf-8")!=body:
            raise SystemExit("2541 independent data mismatch")
    else:
        OUT.write_text(body,encoding="utf-8")
    print("2541 independent",sha256(body.encode()).hexdigest()[:12])

