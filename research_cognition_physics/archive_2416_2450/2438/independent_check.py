"""Tight one-pass certification for the branch-recording isometry."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def vector(lam):
    # Basis order R,A | S,C, with S_z the specified logical Y on the old carrier.
    out = np.zeros(16)
    for t in (0,1):
        for a, prob in enumerate((lam, 1-lam)):
            out[8*t+4*a+2*t+(a^t)] = math.sqrt(prob/2)
    return out


def tensor(ops):
    prod = np.array([[1]])
    for op in ops:
        prod = np.kron(prod,op)
    return prod


def compute():
    I, Z = np.eye(2), np.diag([1.,-1.])
    X = np.array([[0.,1.],[1.,0.]])
    gen = [tensor([Z,I,Z,I]), tensor([Z,Z,I,Z]), tensor([I,X,I,X]), tensor([X,I,X,X])]
    stabilizers = []
    for bits in itertools.product((0,1),repeat=4):
        op = np.eye(16)
        for bit, g in zip(bits,gen):
            if bit:
                op = op@g
        stabilizers.append(op)
    ideal = vector(.5)
    projector = np.outer(ideal,ideal)
    assert np.allclose(sum(stabilizers)/16,projector)
    out=[]
    for lam in (0.5,0.6,0.8,0.9,0.99,1.0):
        a,b=vector(lam),vector(1-lam)
        rho=(np.outer(a,a)+np.outer(b,b))/2
        vis=2*math.sqrt(lam*(1-lam))
        expected=(1+vis)/2
        assert math.isclose(np.trace(projector@rho),expected)
        assert np.allclose(np.diag(projector),np.diag(rho))
        trace_dist=np.linalg.norm(rho-projector,ord="nuc")/2
        assert abs(trace_dist-(1-vis)/2)<1e-10
        # Virtual teleportation upper resource: key plus a single two-level link.
        spectra=np.array([lam,lam,1-lam,1-lam])/2
        ppt_norm=sum(np.sqrt(spectra))**2
        assert math.isclose(ppt_norm/4,expected)
        assert math.isclose(4*min(spectra),2*(1-lam))
        success=2*(1-lam)
        if success>0:
            filtered=np.diag([math.sqrt((1-lam)/lam),1.])
            v=tensor([I,filtered,I,I])@a
            assert np.allclose(v,math.sqrt(success)*ideal)
        avg=np.mean([np.trace(o@rho) for o in stabilizers[1:]])
        assert math.isclose((1+15*avg)/16,expected)
        out.append(dict(largest_initial_key_population=lam,
                        coherent_visibility=round(vis,10),
                        best_deterministic_Choi_fidelity=round(expected,10),
                        minimum_half_diamond=round(trace_dist,10),
                        best_exact_success_per_start=round(success,10),
                        mean_nonidentity_stabilizer=round(float(avg),10)))
    # Example counts are only a design example. Loss always scored minus.
    n, plus, minus, missing, eps, alpha=10000,8770,1080,150,.01,.01
    assert plus+minus+missing==n
    one_sided=math.sqrt(2*math.log(1/alpha)/n)
    lower=(1+15*((plus-minus-missing)/n-2*eps-one_sided))/16
    assert lower>.7
    return {"round":2438,"held_input_with_old_partner":True,"key_tradeoff":out,
            "synthetic_unconditional_stabilizer_case":
            {"starts":n,"plus":plus,"minus":minus,"missing":missing,
             "maximum_misread_rate_per_start":eps,"one_sided_tail":alpha,
             "fidelity_lower":round(lower,10)}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args=parser.parse_args()
    data=(json.dumps(compute(),indent=2,ensure_ascii=False)+"\n").encode()
    out=Path(__file__).with_name("independent_results.json")
    if args.check or out.exists():
        assert data==out.read_bytes()
    else:
        out.write_bytes(data)
    print("2438 independent",hashlib.sha256(data).hexdigest()[:12])
