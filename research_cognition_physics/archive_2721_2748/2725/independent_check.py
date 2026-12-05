"""Independent Choi witness on the full three-station, two-rail one-cargo code."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def trace_norm(matrix):
    return np.linalg.svd(matrix, compute_uv=False).sum()


def verify():
    # At fixed full swap, the signed right-region occupation difference is
    # +1, -1 or 0. Each route allows both unknown payload basis states.
    charge = np.array([0, 0, 1, 1, 0, 0])
    post = np.array([2, 3, 0, 1, 4, 5])
    flows = charge[post]-charge
    rng = np.random.default_rng(2725)
    vector = rng.normal(size=18)+1j*rng.normal(size=18)
    vector /= np.linalg.norm(vector)
    joint = np.outer(vector,vector.conj())
    phases = np.exp(2j*math.pi*flows/3)
    results = []
    for err in (0.,0.03,0.2,0.5,2/3):
        p = 1-err
        amplitudes = np.column_stack([np.where(flows==k,math.sqrt(p),math.sqrt(err/2))
                                      for k in (-1,0,1)])
        factor = amplitudes @ amplitudes.T
        fidelity = (math.sqrt(p)+math.sqrt(2*err))**2/3
        phase_weights = [fidelity,(1-fidelity)/2,(1-fidelity)/2]
        # Full ideal swap has been undone. The residual channel is random phase
        # on flux sectors; the old partner is never acted on.
        lhs = np.repeat(np.repeat(factor,3,axis=0),3,axis=1)*joint
        rhs = np.zeros_like(joint)
        for power,prob in enumerate(phase_weights):
            d=np.repeat(phases**power,3)
            rhs+=prob*d[:,None]*joint*d.conj()[None,:]
        assert np.allclose(lhs,rhs,atol=1e-12)
        assert trace_norm(lhs-joint)/2 <= 1-fidelity+1e-12
        # One coherent alternative in each sector, entangled with an old partner.
        v=np.zeros(18,dtype=complex)
        v[[0,7,14]]=1/math.sqrt(3)
        pure=np.outer(v,v.conj())
        out=pure*np.repeat(np.repeat(factor,3,axis=0),3,axis=1)
        assert abs(trace_norm(out-pure)/2-(1-fidelity))<3e-13
        assert max(abs(factor[i,j]-1) for i in range(6) for j in range(6)
                   if flows[i]==flows[j])<2e-14
        # Unbiased report for epsilon >= 2/3 preserves the entire input.
        results.append({"allowed_error":round(err,8),"half_diamond":round(1-fidelity,10)})
    return {"round":2725,"readout_order":["left to right","right to left","parked"],
            "flux_code_labels":flows.tolist(),"rows":results,"same_flux_coherence":True}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(verify(),ensure_ascii=False,indent=2)+"\n").encode()
    result=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert result.read_bytes()==raw
    else:
        result.write_bytes(raw)
    print("2725 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
