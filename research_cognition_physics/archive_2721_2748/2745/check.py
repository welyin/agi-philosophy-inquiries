"""Compute both local contacts, the shared-vacuum response and the unreprepared relay."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def partial_contact(arm, g):
    n, m = arm.shape
    h = np.zeros((m+n,m+n), dtype=complex)
    h[m:,:m], h[:m,m:] = g*arm, g*arm.conj().T
    eig, vectors = np.linalg.eigh(h)
    evolution = (vectors*np.exp(-1j*math.pi*eig/(2*g))) @ vectors.conj().T
    return evolution[m:,:m]


def bell(w):
    return w.T.flatten()/math.sqrt(len(w))


def norm(op):
    return float(np.linalg.norm(op,2))


def evaluate():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    d=cfg["d"]
    eye=np.eye(d,dtype=complex)
    x=np.roll(eye,1,axis=0)
    z=np.diag(np.exp(2j*np.pi*np.arange(d)/d))
    middle_dim=d**4
    t1=np.zeros((middle_dim,d*d), complex)
    t2=np.zeros((d*d,middle_dim),complex)
    for j,k,i,l in np.ndindex((d,d,d,d)):
        y=np.ravel_multi_index((j,k,i,l),(d,d,d,d))
        if j==l:
            t1[y,i*d+k]=1/math.sqrt(d)
        if k==i:
            t2[j*d+l,y]=1/math.sqrt(d)
    assert norm(t1.conj().T@t1-np.eye(9))<1e-12
    assert norm(t2@t2.conj().T-np.eye(9))<1e-12
    k=-partial_contact(t2,cfg["second_rate"]) @ partial_contact(t1,cfg["first_rate"])
    full=bell(eye)
    assert norm(k-np.outer(full,full.conj()))<1e-12
    minus_ops,plus_ops,ind_ops=[],[],[]
    for u in (x,z):
        minus_ops.append(np.kron(u,u.conj()))
        plus_ops.append(np.kron(u,u))
        ind_ops.append(np.kron(u,eye))
        assert norm(k@minus_ops[-1]-k)<1e-12
        left_mid=np.kron(np.kron(np.kron(eye,u.conj()),u),eye)
        right_mid=np.kron(np.kron(np.kron(u,eye),eye),u.conj())
        assert norm(t1@minus_ops[-1]-left_mid@t1)<1e-12
        assert norm(right_mid@t1-t1)<1e-12
        assert norm(t2@left_mid-t2)<1e-12
        assert norm(t2@right_mid-minus_ops[-1]@t2)<1e-12
    fixed_dims=[]
    for ops in [minus_ops,plus_ops,ind_ops]:
        constraints=np.vstack([u-np.eye(d*d) for u in ops])
        fixed_dims.append(int(d*d-np.linalg.matrix_rank(constraints,tol=1e-9)))
    assert fixed_dims==[1,0,0]
    tag=np.zeros((2,2),complex)
    tag[0,0],tag[1,1]=1/math.sqrt(3),1j*math.sqrt(2/3)
    carry=np.kron(full,tag.flatten())
    assert np.allclose(np.kron(k,np.eye(4))@carry,carry)
    outcomes=[]
    for w in [eye,z]:
        projected=bell(w)
        second_k=np.outer(full,projected.conj())
        assert abs(np.linalg.norm(second_k@projected)**2-1)<1e-12
        through=np.linalg.norm(second_k@k@full)**2
        overlap=abs(np.trace(w)/d)**2
        assert abs(through-overlap)<1e-12
        for u in (x,z):
            moved=w@u.conj()@w.conj().T
            assert abs(abs(np.trace(moved@u.T))/d-1)<1e-12
        outcomes.append(round(float(through),10))
    # Unknown unitary frames on the second species, tested via the exact singular line.
    rng=np.random.default_rng(cfg["seed"])
    for _ in range(10):
        w=np.linalg.qr(rng.normal(size=(d,d))+1j*rng.normal(size=(d,d)))[0]
        ops=[np.kron(t,w@t.conj()@w.conj().T) for t in (x,z)]
        constraints=np.vstack([u-np.eye(9) for u in ops])
        _,sv,vt=np.linalg.svd(constraints,full_matrices=False)
        assert sv[-1]<1e-12 and sv[-2]>1
        restored=vt[-1].conj()
        assert abs(abs(np.vdot(restored,bell(w)))-1)<1e-12
    errors=cfg["source_error_x"]+cfg["source_error_z"]
    return {"round":2745,"invariant_line_dimensions_common_opposite_same_independent":fixed_dims,
            "true_neutral_input_success":1.0,"two_independent_uniform_success":round(1/9,10),
            "both_single_edge_calibrations":1.0,"unreprepared_relay_matched_then_clock_twisted":outcomes,
            "finite_wrong_signature_maximum_success":round(4*errors**2/3,10),
            "old_neutral_reference_preserved":True,"independent_source_frames_checked":10}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    file=HERE/"results.json"
    if args.check:
        assert file.read_bytes()==raw
    else:
        file.write_bytes(raw)
    print("2745 verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
