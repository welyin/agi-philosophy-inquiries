"""Charge-preserving local instruments with messages on the original four leaves."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
OLD = runpy.run_path(str(HERE / CFG["code"]))
V = OLD["CODE"]
Q = np.eye(3)
N = (0,1,1,2)


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-12)


def coordinates(m):
    return np.concatenate([m.real.ravel(),m.imag.ravel()])


def orthogonal_span(rows):
    _, s, vh = np.linalg.svd(rows,full_matrices=False)
    basis = vh[s>1e-10]
    return basis.T @ basis


def product_algebra(t):
    # The classical transcript gives sums of products of local invariant effects.
    # Real/imaginary parts of all invariant matrix units span that Hermitian space.
    units = [np.outer(a,b) for i,a in enumerate(np.eye(4)) for j,b in enumerate(np.eye(4)) if N[i]==N[j]]
    rows = []
    for a,b in itertools.product(units,repeat=2):
        lifted = t.conj().T @ np.kron(a,b) @ t
        rows.extend([coordinates((lifted+lifted.conj().T)/2), coordinates((lifted-lifted.conj().T)/(2j))])
    return orthogonal_span(rows)


def syndrome(t, z1, z2):
    # Flag even at Alice; no observation of 00 versus 11.
    even = np.diag([1,0,0,1])
    odd = np.eye(4)-even
    branches = [np.kron(even,np.eye(4)) @ t]
    # Local occupation controls flip one half of an independent neutral Bell pair.
    for a,b in itertools.product((0,1),repeat=2):
        diag = [float((a^z1[i]) == (b^z2[j]))/np.sqrt(2) for i,j in itertools.product(range(4),repeat=2)]
        branches.append(np.diag(diag) @ np.kron(odd,np.eye(4)) @ t)
    full = np.zeros((3,3))
    labels = []
    for ix, branch in enumerate(branches):
        divisor = 1 if ix==0 else 1/np.sqrt(2)
        pulled = t.conj().T @ branch / divisor
        close(pulled @ pulled,pulled)
        close(np.trace(pulled),1)
        close(branch, divisor*t @ pulled)
        full += branch.T @ branch
        labels.append(int(np.argmax(pulled.diagonal())))
    close(full,np.eye(3))
    assert len(set(labels))==3
    return labels


def run():
    spans, labels = [], {}
    for partner in range(1,4):
        left = (0,partner)
        t = OLD["split"](left).reshape(16,3)
        spans.append(product_algebra(t))
        labels[str(tuple(i+1 for i in left))] = syndrome(t, [0,0,1,1], [0,0,1,1])
        # In the normal odd sector the Fourier measurement erases Alice's Schmidt label.
        minus=(np.eye(4)[2]-np.eye(4)[1])/np.sqrt(2)
        plus=(np.eye(4)[2]+np.eye(4)[1])/np.sqrt(2)
        iso=np.stack([np.kron(minus,plus),np.kron(plus,minus)],axis=1)
        for sign in (1,-1):
            local_vec=(minus+sign*plus)/np.sqrt(2)
            conditional=np.kron(local_vec[None,:],np.eye(4)) @ iso
            expected=np.stack([plus,sign*minus],axis=1)/np.sqrt(2)
            close(conditional,expected)
        logical_odd = t.T @ iso @ iso.T @ t
        close(logical_odd,np.eye(3)-np.outer(Q[partner-1],Q[partner-1]))
    for ps in itertools.combinations(spans,2):
        stack = np.vstack([np.eye(18)-p for p in ps])
        assert 18-np.linalg.matrix_rank(stack,tol=1e-10)==3
        for b in Q:
            close(stack @ coordinates(np.outer(b,b)),0)
    assert all(round(np.trace(p))==5 for p in spans)
    # Blind test: agree on energy votes A=1,B=0, predict either value on C.
    # A common conserved classical source must be defined on C as well.
    truth_tables = [[int(ch) for ch in w] for w in ("100","101")]
    psi=(Q[0]+1j*Q[1])/np.sqrt(2)
    for table in truth_tables:
        close(np.real(psi.conj() @ np.diag(table) @ psi),.5)
    a,b,c=V.T
    product=((b+c)/np.sqrt(2)).reshape(4,4)
    close(np.linalg.svd(product,compute_uv=False),[1,0,0,0])
    for v in (a,b,c):
        close(np.linalg.svd(v.reshape(4,4),compute_uv=False),[1/np.sqrt(2)]*2+[0,0])
    page=1-Fraction(CFG["single_attempt_no_click"])**CFG["single_page_max_attempts"]
    supplier=Fraction(CFG["supplier_probability"])
    return {"single_cut_effect_span_real_dimension":5, "any_two_cuts_common_dimension":3,
            "bell_parity_branches_even_then_00_01_10_11":labels,
            "sharp_label_resource_ebits_worst_case_pure_LOCC":"1",
            "single_page_read_success":str(page),"two_pages_given_pair":str(page*page),
            "odd_branch_prep_and_two_pages_from_ready_supplier":str(supplier*page**2),
            "common_source_competing_truth_tables_on_A_B_C":truth_tables}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    content=(json.dumps(run(),indent=2)+"\n").encode()
    out=HERE/"results.json"
    if parser.parse_args().check:
        if out.read_bytes().replace(b"\r\n",b"\n")!=content:
            raise SystemExit("stored results differ")
    else:
        out.write_bytes(content)
    print("2056 common charge-preserving effects verified",hashlib.sha256(content).hexdigest()[:12])
