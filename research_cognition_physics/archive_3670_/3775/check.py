"""GHZ return on the same split orbital cargo, calibrated words and holdout."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0.,1.],[1.,0.]])
Y = np.array([[0.,-1j],[1j,0.]])
Z = np.diag([1.,-1.])
GHZ = np.zeros(8)
GHZ[[0,7]] = 1 / np.sqrt(2)


def su2(cos_half, axis):
    field = sum(component * basis for component, basis in zip(axis, (X,Y,Z), strict=True))
    return cos_half * I - 1j * np.sqrt(1 - cos_half**2) * field


def commutator(u,v):
    return u @ v @ u.conj().T @ v.conj().T


def p_gate(gate):
    out = np.kron(np.eye(4),gate) @ GHZ
    p = abs(np.vdot(GHZ,out))**2
    assert abs(p - abs(np.trace(gate)/2)**2) < 1.e-12
    return float(p)


def calibrate(u,v):
    return [p_gate(m) for m in (u,v,u@v,u@v.conj().T)]


def amplitude(a,b,c,d):
    return 2*a + 2*b + c + d - 4*a*b - 1


def forecast(values, delta):
    box = [(max(0,p-delta),min(1,p+delta)) for p in values]
    corners = [amplitude(*pt) for pt in itertools.product(*box)]
    lo,hi = max(-1,min(corners)), min(1,max(corners))
    assert lo <= hi
    return [0 if lo*hi<=0 else min(lo**2,hi**2), max(lo**2,hi**2)]


def tidy(v):
    if isinstance(v,dict):
        return {k:tidy(x) for k,x in v.items()}
    if isinstance(v,list):
        return [tidy(x) for x in v]
    if isinstance(v,(float,np.floating)):
        return float(format(v,".10g"))
    return v


def calculate(d):
    a,b = d["half_angle_cosines"]
    eps = d["statistical_halfwidth"]
    delta = eps + d["max_probability_systematic_halfwidth"]
    rng = np.random.default_rng(d["seed"])
    for _ in range(d["random_unitary_checks"]):
        matrices=[]
        for _ in range(2):
            axis=rng.normal(size=3)
            u=su2(rng.uniform(-1,1),axis/np.linalg.norm(axis))
            matrices.append(np.exp(2j*np.pi*rng.random())*u)
        u,v=matrices
        assert abs(amplitude(*calibrate(u,v))**2-p_gate(commutator(u,v)))<1.e-12
    result=[]
    for c in d["normalized_product_trace_candidates"]:
        dot=(a*b-c)/np.sqrt((1-a*a)*(1-b*b))
        u=su2(a,[0,0,1])
        v=su2(b,[np.sqrt(1-dot*dot),0,dot])
        assert abs(np.trace(u@v)/2-c)<1.e-12
        readings=calibrate(u,v)
        band=forecast(readings,delta)
        result.append({"axis_dot":dot,"calibration_probabilities":readings,
            "commutator_actual_probability":p_gate(commutator(u,v)),
            "forecast_probability_interval":band,
            "observed_holdout_acceptance_interval":[max(0,band[0]-delta),min(1,band[1]+delta)]})
    assert result[0]["observed_holdout_acceptance_interval"][1] < result[1]["observed_holdout_acceptance_interval"][0]
    for m in [I,X,Y,Z]:
        for n in [I,X,Y,Z]:
            assert abs(amplitude(*calibrate(m,n))**2-p_gate(commutator(m,n)))<1.e-12
    count=math.ceil(2*math.log(2*5/d["family_failure"])/eps**2)
    t=d["gate_time_s"]
    assert 4*t <= d["hold_s"]
    return tidy({"examples":result,"per_word_heralded_trials_Hoeffding":count,
        "five_words_expected_initial_preparations_upper_if_rate_verified":5*count/d["conditional_herald_probability_lower_illustration"],
        "four_gate_time_ns":4*t*1.e9,"rotation_frequency_MHz":math.acos(a)/(np.pi*t)*1.e-6,
        "central_commutator_test_p":p_gate(commutator(1j*X,1j*Y))})


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    opts=parser.parse_args()
    out=calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    dest=HERE/"results.json"
    if opts.check:
        assert out==json.loads(dest.read_text(encoding="utf8"))
        print("3775 original partner, four-word identity and error bands checked")
    else:
        dest.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
