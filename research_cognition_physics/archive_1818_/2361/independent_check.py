"""Real-axis programming via the original environment, versus a direct matter instrument."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def basis():
    eye=np.eye(3)
    mats=[eye/np.sqrt(3), np.diag([1,-1,0])/np.sqrt(2), np.diag([1,1,-2])/np.sqrt(6)]
    for i,j in [(0,1),(0,2),(1,2)]:
        elem=np.outer(eye[i],eye[j])
        mats.append((elem+elem.T)/np.sqrt(2))
    return np.array(mats)


def evidence():
    mats=basis()
    original=mats.copy()
    original[1:]*=np.sqrt(2/5)
    # Rows indexed by material, columns by original input, environment by Kraus label.
    joint=np.diag([np.sqrt(2/27)]+[5/np.sqrt(27*5)]*5)
    assert np.isclose(np.linalg.norm(joint),1)
    rng=np.random.default_rng(2361)
    old_over_new=[]
    for _ in range(24):
        axis=rng.normal(size=3)
        axis/=np.linalg.norm(axis)
        P=np.outer(axis,axis)
        prog=np.einsum("eij,ij->e",mats,P)
        eff=joint@prog
        material=np.einsum("e,eij->ij",eff,original)
        assert np.linalg.norm(material-np.sqrt(2/27)*P)<1e-14
        assert np.isclose(eff@eff,4/27)
        # Direct instrument read on A,P1, followed by conditional swap of A,P2.
        phi=np.eye(3).ravel()/np.sqrt(3)
        accept=np.kron(np.outer(phi,phi),np.eye(3))
        start=np.kron(np.eye(3),np.kron(axis,axis)[:,None])
        direct=(accept@start).reshape(3,3,3,3).swapaxes(0,2).reshape(27,3)
        expect=np.kron(P,phi[:,None])/np.sqrt(3)
        assert np.linalg.norm(direct-expect)<1e-14
        old_over_new.append(np.linalg.norm(material)**2/np.linalg.norm(direct)**2)
        v=np.cross(axis,np.eye(3)[np.argmin(abs(axis))])
        v/=np.linalg.norm(v)
        unmonitored=np.einsum("eij,j,k,elk->il",original,v,v,original)
        assert np.isclose(v@unmonitored@v,3/5)
        assert np.linalg.norm(accept@start@v)<1e-14
    assert np.allclose(old_over_new, 2/9)
    return {"old_environment_row_squared_norm_on_program":str(F(4,27)),
            "retained_matter_Kraus_squared_coefficient":str(F(2,27)),
            "original_scalar_probe_success_given_all_ready":str(F(2,81)),
            "direct_singlet_swap_clean_coefficient":str(F(1,3)),
            "direct_scalar_probe_success_given_all_ready":str(F(1,9)),
            "gain_when_matter_access_is_allowed":str(F(9,2)),
            "orthogonal_real_w_input_fidelity_old_and_direct_total_channel":[str(F(3,5)),"1"],
            "two_imperfect_reversed_preparations_penalty":str(F(3,4)**2),
            "program_axes_checked":24}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evidence(),indent=2)+"\n").encode()
    output=HERE/"independent_results.json"
    if args.check:
        if raw!=output.read_bytes():
            raise SystemExit("2361 independent mismatch")
    else:
        with output.open("xb") as stream:
            stream.write(raw)
    print("2361 independent",hashlib.sha256(raw).hexdigest()[:12])
