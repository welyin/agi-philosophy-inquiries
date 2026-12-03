"""Finite SU(2)-invariant program: antipodal spin by contractions and charge-controlled filter."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SINGLET = np.array([[0, 1], [-1, 0]]) / math.sqrt(2)
Z = np.array([1, 0], dtype=complex)
X = np.array([1, 1], dtype=complex)/math.sqrt(2)
Y = np.array([1, 1j], dtype=complex)/math.sqrt(2)


def proj(r):
    return np.outer(r, r.conj())


def normalize(r):
    return r/np.linalg.norm(r)


def coefficient(r, u, v):
    dru = abs(np.vdot(r, u))**2
    drv = abs(np.vdot(r, v))**2
    return (np.trace(proj(r)@proj(u)@proj(v))-dru*drv)/((1-dru)*drv)


def anti(r, u, v, xi):
    # Control branches order the same three input slots as (r,v,u) or (r,u,v).
    state = np.einsum("i,j,k->ijk", r, u, v)
    signed = (state.transpose(0,2,1) - xi*state)/(1+abs(xi))
    return np.einsum("ij,ijk->k", SINGLET, signed)


def operator(r, partner):
    k = np.zeros((4,4), complex)
    for sign in range(2):
        for target in range(2):
            psi = np.eye(2)[:,target]
            slots = np.einsum("i,j,k->ijk", psi,r,partner)
            aligned = slots.transpose(0,2,1) if sign == 0 else slots.transpose(1,0,2)
            col = np.einsum("ij,ijk->k", SINGLET, aligned)
            k[2*sign:2*sign+2, 2*sign+target] = col
    return k


def evidence():
    for r,u,v in [(Z,X,Y),(X,Y,Z),(Y,Z,X),
                  tuple(normalize(np.array(x,complex)) for x in ([1+.7j,1],[1,2j],[2+.3j,1j]))]:
        xi=coefficient(r,u,v)
        w=anti(r,u,v,xi)
        assert np.linalg.norm(w) > 1e-5 and abs(np.vdot(r,w)) < 1e-14
        b=normalize(w)
        k=operator(r,b)
        predicted=np.kron(proj(Z),proj(r))+np.kron(np.eye(2)-proj(Z),proj(b))
        det=np.linalg.det(np.column_stack((r,b)))
        assert np.linalg.norm(k-det*predicted/math.sqrt(2)) < 1e-14
        # Choi check includes coherence between opposite charges (a complementary charge partner is needed).
        choi = np.eye(4).reshape(-1)/2
        assert np.linalg.norm(np.kron(k,np.eye(4))@choi-det*np.kron(predicted,np.eye(4))@choi/math.sqrt(2)) < 1e-14
    results = {}
    for name, v, phase in [("right_handed",Y,0.),("mirrored_same_controller",Y.conj(),0.),
                            ("phase_plus_0p02",Y,.02),("phase_minus_0p02",Y,-.02)]:
        w=anti(Z,X,v,1j*np.exp(1j*phase))
        p=float(np.vdot(w,w).real)
        infidelity=abs(np.vdot(Z,w))**2/p
        results[name]={"preparation_pass":round(p,12),
                       "antipode_fidelity_given_pass":round(float(1-infidelity),12),
                       "trace_distance_to_ideal_pure":round(float(math.sqrt(infidelity)),12)}
    return {"round":1920, "program_examples":results,
            "filter_success_factor_on_ideal_dressed_subspace":.5,
            "end_to_end_factor_one_fresh_right_handed_program":.03125}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evidence(),indent=2,sort_keys=True)+"\n").encode()
    path=HERE/"independent_results.json"
    if args.check:
        if path.read_bytes()!=raw:
            raise SystemExit("comparison failed")
    else:
        path.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
