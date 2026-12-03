"""Recover the joint reports of two successors without reading the retired devices."""

import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent
OLD = ARCHIVE.parent.parent / "猜想/知行闭环的分化与物质生成猜想/闭环分化验证"


def equal(a,b):
    np.testing.assert_allclose(a,b,atol=2e-12,rtol=0)


def archived_source():
    source = runpy.run_path(str(ARCHIVE/"1838/check.py"))
    prior = runpy.run_path(str(ARCHIVE/"1838"/source["CFG"]["source"]))
    gamma,live,old,ham,duration,_,_ = prior["prep"]()
    sigma = np.diag([.25,.25,.1,.1,.1,.1,.1])
    converter = np.kron(source["converter"](),np.eye(7))
    rows = {}
    for t in (1,2):
        transfer = converter @ old["unitary"](ham,t*duration)
        for lam in (-1,0,1):
            rho = transfer @ np.kron(gamma+lam*(live-gamma),sigma) @ transfer.conj().T
            state = rho.reshape(3,7,3,7)
            rows[t,lam] = np.array([
                np.trace(state[:,block,:,block],axis1=1,axis2=3).diagonal().real
                for block in (slice(0,2),slice(2,7))])
            equal(rows[t,lam].sum(),1.)
    return rows


def old_successor_gate():
    sys.path.insert(0,str(OLD))
    try:
        old = runpy.run_path(str(OLD/"living_ledger_succession.py"))
    finally:
        sys.path.pop(0)
    local = old["handover_columns"](2)
    equal(np.kron(local,local),np.eye(4))
    for successor_xor in (0,1):
        for challenge in (0,1):
            assert old["probe_outputs"](successor_xor,challenge)[successor_xor] == challenge


def joint_fault_kernel(sign,fault):
    """Honest correlated labels, or a correlated miswrite with fixed one-site laws."""
    kernel = np.zeros((3,3,3))
    for j,c in enumerate([-.8,1.,1.]):
        kernel[j,j,j] = 1-fault
        for a in range(2):
            for b in range(2):
                parity = 1 if a==b else -1
                kernel[j,a,b] += fault*(1+sign*parity*c)/4
    equal(kernel.sum(axis=(1,2)),np.ones(3))
    assert kernel.min()>=0
    return kernel


def clean(x):
    value=np.asarray(x).round(10)
    return np.where(abs(value)<1e-11,0.,value).tolist()


def run():
    old_successor_gate()
    raw = archived_source()
    old_1845 = json.loads((ARCHIVE/"1845/results.json").read_bytes())["rows"]
    for lam in (-1,0,1):
        registered=old_1845[str(lam)]["boundary_four_six_by_both_no_record_x_y"]
        np.testing.assert_allclose(registered,raw[2,lam],atol=6e-11,rtol=0)
    frozen=np.concatenate([raw[2,lam] for lam in (-1,0,1)])
    equal(frozen @ np.array([-4/5,1,1]),0.)
    assert np.linalg.matrix_rank(frozen,tol=1e-11)==2
    design=np.array([raw[2,1][1],raw[2,-1][1],raw[1,1][1]])
    exact_design=np.array([[5,4,0],[5,0,4],[6,4,0]])/18
    equal(design,exact_design)
    inverse=np.linalg.inv(design)
    equal(inverse,[[-18,0,18],[27,0,-22.5],[22.5,4.5,-22.5]])
    heldout=raw[1,-1][1]
    equal(heldout,design[0]+design[1]-design[2])
    competitors=[]
    for fault in (.25,1.):
        a,b = [joint_fault_kernel(sign,fault) for sign in (1,-1)]
        equal(a.sum(axis=1),b.sum(axis=1))
        equal(a.sum(axis=2),b.sum(axis=2))
        flat_a,flat_b = [item.reshape(3,9) for item in (a,b)]
        equal(frozen@flat_a,frozen@flat_b)
        for k in (flat_a,flat_b):
            observed=design@k
            equal(inverse@observed,k)
            equal(heldout@k,observed[0]+observed[1]-observed[2])
        trace_indicator=np.eye(3).ravel()
        agree_a,agree_b=[k@trace_indicator for k in (flat_a,flat_b)]
        raw_difference=design[2]@(agree_a-agree_b)
        equal(raw_difference,-2*fault/45)
        equal(heldout@(agree_a-agree_b),2*fault/45)
        competitors.append({"miswrite_probability":fault,
            "agreement_by_input_first":clean(agree_a),"agreement_by_input_second":clean(agree_b),
            "at_one_contact_six_flag_and_agree_each_original_trial":clean([design[2]@agree_a,design[2]@agree_b]),
            "conditional_on_six_agreement_gap_at_one_contact_plus":round(raw_difference/design[2].sum(),10),
            "one_contact_minus_holdout_raw_agreement_gap":round(heldout@(agree_a-agree_b),10)})
    return {"record_order":["empty","x","y"],"source_rows":"Joint six flag and axis per original trial",
            "training_order":["2t plus","2t minus","t plus"],"source_design":clean(design),
            "inverse":clean(inverse),"max_raw_error_amplification_by_input":clean(abs(inverse).sum(axis=1)),
            "holdout_order":"t minus","source_holdout":clean(heldout),
            "sharp_per_original_trial_one_contact_distinction_from_any_two_frozen_equivalents":round(2/45,10),
            "fault_competitors":competitors}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=HERE/"independent_results.json"
    results=run()
    if args.check:
        if json.loads(output.read_bytes())!=results:
            raise SystemExit("1846 successor calibration differs from the archived results")
    else:
        output.write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print("1846 independent",hashlib.sha256(output.read_bytes()).hexdigest()[:12])
