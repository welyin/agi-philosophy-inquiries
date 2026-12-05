"""Remote CNOT using two distinct local payloads and the actual surviving 1987 pair."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import runpy

import numpy as np


ROOT = Path(__file__).resolve().parent
I = np.eye(2)
X = np.array([[0,1],[1,0]])
Z = np.diag([1,-1])
H = (X+Z)/math.sqrt(2)
K = np.kron
BELL = np.array([1,0,0,1])/math.sqrt(2)


def close(a,b):
    np.testing.assert_allclose(a,b,atol=3e-12,rtol=0)


def material(cfg):
    path = ROOT/cfg["pair_source"]
    prior = runpy.run_path(str(path.with_name("check.py")))
    setup = json.loads(path.read_bytes())
    cells, _ = prior["api"]("material_pulse",setup)
    neutral, _ = prior["api"]("neutral_loader",setup)
    cnot = neutral["controlled_x"](0,1)[::2,::2]
    d, ready = prior["extract_gate"](cells,math.pi/3)
    r, tuned = prior["extract_gate"](cells,math.pi/2)
    for s,t in product((-1,1),repeat=2):
        v = prior["gate_with_page"](s,t,d,r,cnot)
        prob, state = prior["pass_block"](v,v,cnot)
        close(prob,3/8)
        close(np.outer(state,state.conj())/prob,np.outer(BELL,BELL))
    e = abs(ready[3,2])**2
    pair_prob = F(27,128)
    close(3/8*e**2,float(pair_prob))
    return cnot, ready, tuned, pair_prob


def meter(ready, angle):
    # A single-contact instrument is indexed by actual transfer to the other site.
    arm = ready.reshape(2,2,2,2)
    k = [arm[:,out,:,0] for out in range(2)]
    for hit_one,hit_zero in product(range(2), repeat=2):
        op = X @ k[hit_zero] @ X @ k[hit_one]
        if hit_one + hit_zero == 1:
            p = np.outer(I[:,hit_one],I[:,hit_one])
            close(op,-1j*math.sin(angle)*p)
        else:
            close(op,math.cos(angle)*I if not hit_one else 0)


def remote_blocks(cnot):
    # Registers in station order [control, a | b, target].
    source = np.zeros((16,4))
    for c,t in product(range(2),repeat=2):
        source[:,2*c+t]=K(K(I[:,c], BELL),I[:,t])
    unitary = K(np.eye(4),K(H,I)) @ K(cnot,cnot)
    states = (unitary @ source).reshape(2,2,2,2,4)
    raw = {}
    for m,n in product(range(2),repeat=2):
        op = states[:,m,n,:,:].reshape(4,4)
        byproduct = K(np.linalg.matrix_power(Z,n),np.linalg.matrix_power(X,m))
        close(2*op,(-1)**(m*n)*byproduct@cnot)
        close(op.conj().T @ op,np.eye(4)/4)
        raw[m,n]=op
    return raw


def audit_error(cnot,state):
    # Both laboratories independently Bell-measure [output, local analyzer half].
    read = K(H,I) @ cnot
    local = K(state,BELL).reshape(2,2,2,2).transpose(0,2,1,3).reshape(16)
    records = (K(read,read) @ local).reshape(2,2,2,2)
    hist = np.zeros((2,2))
    for ax,az,bx,bz in product(range(2),repeat=4):
        hist[az^bz, ax^bx] += abs(records[ax,az,bx,bz])**2
    return hist


def page_audits(cnot,raw):
    probe = K(H[:,0],I[:,0])
    policies = ("true","one_stale","swapped","independent_stale")
    output = {}
    for tag in policies:
        hist = np.zeros((2,2))
        choi_ok = 0.
        for m,n,i,j in product(range(2),repeat=4):
            a,b = {"true":(m,n),"one_stale":(i,n),"swapped":(n,m),
                   "independent_stale":(i,j)}[tag]
            corr = K(np.linalg.matrix_power(Z,b),np.linalg.matrix_power(X,a))
            op = 2*corr@raw[m,n]
            hist += audit_error(cnot,op@probe)/16
            choi_ok += abs(np.trace(cnot.T@op)/4)**2 / 16
        close(hist.sum(),1.)
        close(choi_ok,hist[0,0])
        output[tag] = {"error_prob_mn":np.round(hist.flatten(),12).tolist(),
                       "process_F":round(choi_ok,12)}
    return output


def num(x):
    return round(float(x),12)


def compute(cfg):
    cnot, ready,tuned,h = material(cfg)
    meter(ready,math.pi/3)
    meter(tuned,math.pi/2)
    rows = {}
    for r in cfg["caps"]:
        fail = F(1,4)**r
        suc = (1-fail)**2
        rows[str(r)] = {"both_pages_received_given_pair":num(suc),
            "end_to_end_fixed_ready_source_block":num(h*suc),
            "correct_if_blind_guess_on_timeout_given_pair":num((1-fail/2)**2),
            "end_to_end_two_blocks_and_six_readouts_in_audit":num(h*h*(1-fail)**6),
            "mean_reader_rounds_per_page_before_cutoff":num((1-fail)/F(3,4))}
    audits = page_audits(cnot,remote_blocks(cnot))
    close(audits["swapped"]["error_prob_mn"],[.5,0,0,.5])
    close(audits["independent_stale"]["error_prob_mn"],np.full(4,.25))
    return {"source_ready_block_success":num(h),"caps":rows,"audits":audits,
            "record_order":"00,01,10,11 in (wrong target flip,wrong control sign)",
            "each_true_record_pair_probability":.25,"one_balanced_no_click_probability":.25}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=compute(json.loads((ROOT/"inputs.json").read_bytes()))
    out=json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+"\n"
    dest=ROOT/"results.json"
    if args.check:
        assert out==dest.read_text(encoding="utf-8"),"results differ"
    else:
        dest.write_text(out,encoding="utf-8")
    print(hashlib.sha256(out.encode()).hexdigest()[:12])
