"""Quantum three-mode tripod and the cost of exporting its geometric qubit."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def exp_generator(mat):
    e,v=np.linalg.eigh(mat)
    return (v*np.exp(1j*e))@v.conj().T


def logical_frame(weights):
    # The rows of the orthonormal complement specify three distinguishable photon records.
    b=np.sqrt(weights/np.sum(weights))
    r=np.array([b[1],-b[0],0.])
    r/=np.linalg.norm(r)
    return np.stack([r,np.cross(r,b)],axis=1)


def loop(frame,a,b):
    out=np.eye(2,dtype=complex)
    for dx,dy in [(a,0),(0,b),(-a,0),(0,-b)]:
        generator=dx*np.outer(frame[0],frame[0])+dy*np.outer(frame[1],frame[1])
        out=exp_generator(generator)@out
    return out


def schmidt_test(code):
    # State of a reference qubit, a 3-level atom and a 3-mode single-tag subspace.
    joint=np.zeros((2,3,3),complex)
    for j in range(3):
        joint[:,j,j]=code[j]/np.sqrt(2)
    target=code.T.reshape(-1)/np.sqrt(2)
    joint_flat=joint.reshape(6,3)
    rho=joint_flat@joint_flat.conj().T
    unconditioned=np.vdot(target,rho@target).real
    corrected=np.zeros((6,6),complex)
    herald=[]
    for l in range(3):
        phases=np.exp(2j*np.pi*l*np.arange(3)/3)
        chi=np.einsum("rjp,p->rj",joint,phases.conj()/np.sqrt(3))
        herald.append(float(np.vdot(chi,chi).real))
        chi=(chi*phases).ravel()
        corrected+=np.outer(chi,chi.conj())
    restored=np.vdot(target,corrected@target).real
    assert np.allclose(herald,[1/3]*3) and abs(restored-1)<2e-13
    return {"atom_only_entanglement_fidelity":float(unconditioned),
            "fourier_probabilities":herald,"feed_forward_fidelity":float(restored)}


def compute(data):
    rows=[]
    for n in data["initial_photon_counts_in_excited_sector"]:
        weights=(np.array(n)+1)*np.array(data["single_photon_couplings"])**2
        frame=logical_frame(weights)
        A=loop(frame,*data["rectangle_A"])
        B=loop(frame,*data["rectangle_B"])
        ab=B@A
        ba=A@B
        trace=abs(np.trace(ab.conj().T@ba))
        psi=np.array(data["input_dark_coefficients"])
        obs={}
        for name,U in [("A_then_B",ab),("B_then_A",ba)]:
            code=frame@U
            obs[name]={"atom_populations":(abs(code@psi)**2).tolist(),**schmidt_test(code)}
        rows.append({"background_counts":n,"joint_doublet_gap_in_single_coupling_units":
                     float(np.sqrt(sum(weights))),"loop_pair_process_fidelity":float((trace/2)**2),
                     "operators_projectively_distinct":bool(trace<2-1e-8),"readings":obs})
    return rows


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-10,abs_tol=3e-13)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=compute(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8")))
    path=HERE/"independent_results.json"
    if args.check:
        assert same(data,json.loads(path.read_text(encoding="utf8")))
        print("3410 joint two-loop order, one-quantum records and full-reference recovery verified.")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
