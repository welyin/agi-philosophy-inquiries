"""Two measured leaf contacts certify delivery of the old three-address code."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def verify(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-11)


def number(x):
    y=round(float(np.real(x)),10)
    return y if y else 0.


def calculate():
    path=HERE/"../2331/check.py"
    spec=importlib.util.spec_from_file_location("material2331",path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    old=importlib.util.spec_from_file_location("basis2283",HERE/"../../archive_2268_2304/2283/check.py")
    base=importlib.util.module_from_spec(old)
    old.loader.exec_module(base)
    physical=base.physical_basis()
    code=physical[:,1:4]
    dim=3
    eye=np.eye(dim)
    bell=eye.reshape(-1)/np.sqrt(dim)
    mg=np.eye(64)
    q=np.zeros((9,9),complex)
    parent=np.zeros((25,25),complex)
    for pair,absent in [((0,2),(4,5)),((2,4),(0,1))]:
        s=m.physical_swap(*pair)/2-mg/4
        k=code.conj().T@s@code
        verify(k.imag,0.)
        local2=(mg+3*(mg-m.physical_swap(*absent))/2)/16
        verify(code.conj().T@local2@code,k@k)
        raw_second=code.conj().T@(s@s)@code
        verify(raw_second,3*eye/16-k/2)
        assert np.linalg.norm(raw_second-k@k)>.1
        delta=np.kron(eye,k)-np.kron(k.T,eye)
        q+=delta@delta
        local5=physical.conj().T@local2@physical
        s5=physical.conj().T@s@physical
        parent+=np.kron(np.eye(5),local5)+np.kron(local5,np.eye(5))-2*np.kron(s5,s5)
    cut=np.kron(np.eye(5)[:,1:4],np.eye(5)[:,1:4])
    verify(cut.conj().T@parent@cut,q)
    rounded=np.rint(16*q.real).astype(np.int64)
    assert np.max(np.abs(16*q-rounded))<1e-12
    integer=rounded.astype(object)
    # Verify coefficients exactly by Newton's trace identities over the integers.
    identity=np.eye(9,dtype=int).astype(object)
    cumulative=identity.copy()
    coeff=[1]
    for j in range(1,10):
        cumulative=integer@cumulative
        tr=np.trace(cumulative)
        assert tr%j==0
        nxt=-tr//j
        coeff.append(int(nxt))
        cumulative+=nxt*identity
    expected=np.array([1],dtype=int)
    for fac in ([1,0],[1,-2],[1,-5],[1,-6],[1,-9],[1,-15,18],[1,-19,58]):
        expected=np.convolve(expected,fac)
    verify(coeff,expected)
    gap=(15-3*np.sqrt(17))/32
    vals,vec=np.linalg.eigh(q)
    verify(vals[:2],[0,gap])
    verify(q@bell,0.)
    mix=np.diag([1/3,0,0,0,1/3,0,0,0,1/3])
    verify(np.trace(mix@q),1/6)
    verify(bell@mix@bell,1/3)
    # A same-platform finite example: compare with unacted ideal partner after applying
    # the 2331 forward move and reversing its ideal signed permutation in analysis.
    hd=16*sum((mg+m.physical_swap(j,j+1))/2 for j in (0,2,4))
    acted=mg
    target=eye
    for i,j in ((0,2),(2,4)):
        v=m.physical_swap(i,j)/2-mg/4
        acted=m.evolution(hd+v,2*np.pi)@acted
        target=m.evolution(code.conj().T@(hd+v)@code,2*np.pi)@target
    mat=target.conj().T@code.conj().T@acted@code
    prepared=mat.T.reshape(-1)/np.sqrt(3)
    passed=np.vdot(prepared,prepared).real
    exact=abs(np.vdot(bell,prepared))**2
    witness=np.vdot(prepared,q@prepared).real
    lower=passed-witness/gap
    assert 0<lower<=exact+1e-13
    return {"round":2334,"exact_char_poly_16Q_descending":coeff,"gap":number(gap),
            "two_reads_classical_labels":{"Q":number(1/6),"Bell":number(1/3)},
            "one_common_physical_2331_example":{"code_pass":number(passed),"full_Bell":number(exact),
            "Q_weighted_by_code_pass":number(witness),"certified_full_Bell_lower":number(lower)},
            "illustrative_conditional_Q_5e_minus_5_accept_0999_full_Bell_lower":
                number(.999*(1-.00005/gap)),
            "rigorous_unfiltered_total_norm_upper":3.25,"new_experimental_samples":0}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode("utf-8")
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if data!=path.read_bytes():
            raise SystemExit("2334 independent replay mismatch")
    else:
        with path.open("xb") as out:
            out.write(data)
    print("2334 independent",hashlib.sha256(data).hexdigest()[:12])
