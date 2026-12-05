"""Test which midpoint is forced by the physical adjustments and two distinct source contracts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

I = np.eye(2, dtype=complex)
X = I[::-1].copy()
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])


def exponent(v):
    length = np.linalg.norm(v)
    if length == 0:
        return I
    return np.cos(length) * I + 1j * (np.sin(length)/length) * sum(a*b for a,b in zip(v,(X,Y,Z)))


def linear_combination(u, v, t):
    # Selector ancilla prepare, controlled branches, inverse prepare, both readouts.
    selector = np.array([[np.sqrt(1-t), -np.sqrt(t)], [np.sqrt(t), np.sqrt(1-t)]])
    arms = np.zeros((4,4), complex)
    arms[:2,:2], arms[2:,2:] = u, v
    out = np.kron(selector.T,I) @ arms @ np.kron(selector,I)
    return out[:2,:2], out[2:,:2]


def compute():
    rng = np.random.default_rng(2692)
    largest = 0.
    min_prob = 1.
    for _ in range(80):
        u,v,left,right = [exponent(rng.uniform(-0.22,0.22,3)) for _ in range(4)]
        j = lambda w: w.T.reshape(-1)/np.sqrt(2)
        a,b = linear_combination(u,v,0.5)
        scale = np.sqrt(np.trace(a.conj().T@a).real/2)
        mid = a/scale
        # Algebraic square from the actual two-branch hardware.
        rel = u.conj().T @ mid
        largest = max(largest,np.linalg.norm(rel@rel - u.conj().T@v),
                      np.linalg.norm(mid.conj().T@mid-I),
                      np.linalg.norm(a.conj().T@a+b.conj().T@b-I))
        a2,_ = linear_combination(left@u@right,left@v@right,0.5)
        largest = max(largest,np.linalg.norm(a2/scale-left@mid@right))
        # Alternative finite histories, each with an idle arm. Contract the actual filter.
        first = np.r_[1.,j(u)]/np.sqrt(2)
        second = np.r_[1.,j(v)]/np.sqrt(2)
        history = np.outer(first,second)
        lifted = (history[1:,0]+history[0,1:])/np.sqrt(2)
        largest = max(largest,np.linalg.norm(lifted - j(mid)*scale/np.sqrt(2)))
        for t in (0., 0.17, 0.29, 0.5):
            good, bad = linear_combination(u,I,t)
            p = np.trace(good.conj().T @ good).real/2
            min_prob = min(min_prob,p)
            largest = max(largest,np.linalg.norm(good.conj().T@good-p*I),
                          np.linalg.norm(good.conj().T@good+bad.conj().T@bad-I))
    assert largest < 1e-11
    grid = []
    for n in range(1,7):
        # Ordinary sample Stinespring residual b(w²)-w*a(w²) in odd/even powers.
        # At 2n+2 distinct nodes this is an ordinary square Vandermonde.
        size = 2*n+2
        w = np.exp(2j*np.pi*np.arange(size)/size)
        design = w[:,None]**np.arange(size)
        singular = np.linalg.svd(design,compute_uv=False)
        assert np.allclose(singular,np.sqrt(size))
        grid.append({"n":n,"coefficient_columns":size,"rank":int(np.linalg.matrix_rank(design))})
    return {"round":2692,"local_unitary_pairs":80,"max_matrix_residual_12dp":round(float(largest),12),
            "minimum_success_for_checked_coordination_settings":round(float(min_prob),10),
            "interpolation_rank_examples":grid}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    data=compute()
    path=Path(__file__).with_name("results.json")
    if checking:
        assert data==json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
    print("2692 verified",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
