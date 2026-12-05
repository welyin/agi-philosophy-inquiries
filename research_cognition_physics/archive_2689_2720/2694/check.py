"""Build the full unitary word for a tree of meetings, including all ancillas and signs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

I = np.eye(2, dtype=complex)
PAULIS = (I[::-1].copy(), np.array([[0,-1j],[1j,0]]), np.diag([1,-1]))


def from_quaternion(q):
    return q[0]*I + 1j*sum(z*p for z,p in zip(q[1:],PAULIS))


def turn(cosine):
    sine = np.sqrt(max(0, 1-cosine**2))
    return np.array([[cosine,-sine],[sine,cosine]])


def meeting_word(u, v, t, calibrated_scale):
    # Shorter child uses idle scratch to match the larger one's physical signature.
    dim = max(len(u), len(v))
    u = np.kron(np.eye(dim//len(u)),u)
    v = np.kron(np.eye(dim//len(v)),v)
    select = np.zeros((2*dim,2*dim),complex)
    select[:dim,:dim], select[dim:,dim:] = u,v
    prep = np.kron(turn(np.sqrt(1-t)),np.eye(dim))
    arms = prep.T @ select @ prep
    s_word = np.kron(turn(1/(2*calibrated_scale)),arms)
    signs = np.ones(len(s_word))
    signs[:2] = -1
    reflected = signs[:,None]*s_word.conj().T*signs[None,:]
    return -s_word @ reflected @ s_word


def build_tree(quats):
    basis = np.asarray(quats)
    ledger = basis @ basis.T
    words = [from_quaternion(q) for q in basis]
    weights = list(np.eye(len(words)))
    steps = [(0,1,0.5),(1,2,0.5),(3,4,0.5),(5,0,0.23)]
    maxerr = 0.
    for a,b,t in steps:
        raw = (1-t)*weights[a]+t*weights[b]
        # Only the initial calibration ledger supplies the attenuation.
        scale = np.sqrt(raw @ ledger @ raw)
        w = meeting_word(words[a],words[b],t,scale)
        weights.append(raw/scale)
        words.append(w)
        target = from_quaternion(weights[-1] @ basis)
        err = np.linalg.norm(w[:2,:2] - target)
        leak = np.linalg.norm(w[2:,:2])
        maxerr = max(maxerr,err,leak)
        for j,old in enumerate(weights[:-1]):
            predicted = weights[-1] @ ledger @ old
            actual = np.trace(w[:2,:2].conj().T @ words[j][:2,:2]).real/2
            maxerr=max(maxerr,abs(actual-predicted))
    assert maxerr<1e-10
    return maxerr,len(words[-1])


def compute():
    q = np.array([[1.,0,0,0],[1,0.22,0.13,-0.09],[1,-0.06,0.14,0.21]])
    q /= np.linalg.norm(q,axis=1,keepdims=True)
    maxerr,dim = build_tree(q)
    u,v=map(from_quaternion,q[1:])
    s=np.linalg.norm((q[1]+q[2])/2)
    oracle=(u+v)/(2*s)
    offsets=[]
    for factor in (0.96,0.98,1.,1.02,1.04):
        estimate=factor*s
        w=meeting_word(u,v,0.5,estimate)
        a=s/(2*estimate)
        g=3*a-4*a**3
        assert np.linalg.norm(w[:2,:2]-g*oracle)<1e-12
        failure=np.linalg.norm(w[2:,0])**2
        assert abs(failure-(1-g*g))<1e-12
        offsets.append({"estimate_ratio":factor,"flag_leakage":round(float(failure),10)})
    return {"round":2694,"recursive_meetings":4,"initial_words":3,"depth":3,
            "physical_unitary_dimension_last_word":dim,"max_column_or_ledger_error_12dp":round(float(maxerr),12),
            "calibration_tests":offsets}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=compute()
    path=Path(__file__).with_name("results.json")
    if check:
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2694 verified",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
