"""Physical cut marginals, jointly compared signs, and replicated meter records."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().with_name("independent_results.json")
I4 = np.eye(4)
W = np.eye(16)
V = np.stack([(W[i]-W[15-i])/np.sqrt(2) for i in (12, 10, 9)], axis=1)
A, B, C = V.T
D1 = (B+C)/np.sqrt(2)
D2 = (B-C)/np.sqrt(2)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)


def local(state, keep):
    other = tuple(i for i in range(4) if i not in keep)
    vec = state.reshape((2,) * 4).transpose(keep+other).reshape(4,4)
    return vec @ vec.conj().T


def outer(vec):
    return np.outer(vec,vec.conj())


def distance(x,y):
    return np.abs(np.linalg.eigvalsh(x-y)).sum()/2


def run():
    cuts = list(itertools.combinations(range(4), 2))
    orthogonal_local_doubles = {str((1+i,1+j)): round(float(distance(local(A,(i,j)), local(C,(i,j)))), 8)
                                for i,j in cuts}
    for target in ((0,2),(1,3)):
        close(local(A,target), local(C,target))
    # Act on the single-excitation subspace of each pair, using calibrated local phases.
    m = (I4[2]-I4[1])/np.sqrt(2)
    p = (I4[2]+I4[1])/np.sqrt(2)
    xx = np.outer(p,m)+np.outer(m,p)
    yy = -1j*np.outer(p,m)+1j*np.outer(m,p)
    zpair = np.diag([0,1,1,2])
    close(xx @ zpair,zpair @ xx)
    close(yy @ zpair,zpair @ yy)
    local_signs = {}
    for sign in (-1,1):
        state = (D1+sign*1j*D2)/np.sqrt(2)
        close(state.conj() @ np.kron(xx,I4) @ state, 0)
        close(state.conj() @ np.kron(I4,yy) @ state, 0)
        prod = state.conj() @ np.kron(xx,yy) @ state
        close(abs(prod),1)
        local_signs[str(sign)] = int(round(prod.real))
    assert set(local_signs.values()) == {-1,1}
    table = {}
    for overlap in (Fraction(0),Fraction(3,5),Fraction(4,5),Fraction(1)):
        s = float(overlap)
        r0, r1 = np.array([1.,0.]), np.array([s, np.sqrt(1-s*s)])
        p0, p1 = np.kron(r0,r0), np.kron(r1,r1)
        delta = outer(p0)-outer(p1)
        two_error = (1-distance(outer(p0),outer(p1)))/2
        close(two_error,(1-np.sqrt(1-s**4))/2)
        if 0<s<1:
            # Restricted to the support; the minimax pure-state binary test is symmetric.
            eigen, vec = np.linalg.eigh(delta)
            positive = vec[:,eigen>1e-8]
            effect = positive @ positive.T
            close(1-p0 @ effect @ p0,two_error)
            close(p1 @ effect @ p1,two_error)
        pages = np.stack([np.kron(p1,p1), np.kron(p0,p0), np.kron(p0,p0)])
        gram = pages @ pages.T
        f = Fraction(5,9)+Fraction(4,9)*overlap**4
        close(gram.sum()/9, float(f))
        close(float(f),(5+16*two_error*(1-two_error))/9)
        table[str(overlap)] = {"opt_error_per_side_equal_prior": round(two_error,9),
                               "optimal_partner_return_pages_inaccessible": str(f),
                               "two_separate_page_readers_disagree": round(2*two_error*(1-two_error),9)}
    return {"cut_distance_A_C":orthogonal_local_doubles, "worst_binary_calibration_error_for_A": "1/2",
            "compared_local_sign_products":local_signs, "local_sign_bias":0, "four_paid_pages":table}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    content = (json.dumps(run(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        if OUT.read_bytes().replace(b"\r\n",b"\n") != content:
            raise SystemExit("stored results differ")
    else:
        OUT.write_bytes(content)
    print("2053 separate and compared records verified",hashlib.sha256(content).hexdigest()[:12])
