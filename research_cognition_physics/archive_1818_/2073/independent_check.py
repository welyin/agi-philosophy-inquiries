"""The sign representation is a second recoverable branch of the material instrument."""
import argparse
import hashlib
import itertools
import json
from math import pi,sqrt
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
PERMS=list(itertools.permutations(range(3)))


def parity(p):
    return (-1)**sum(p[i]>p[j] for i in range(3) for j in range(i+1,3))


def permute(d,p):
    return np.eye(d**3).reshape(d,d,d,-1).transpose((*p,3)).reshape(d**3,-1)


def incoming():
    sym=sum(permute(3,p) for p in PERMS)/6
    alt=sum(parity(p)*permute(3,p) for p in PERMS)/6
    mixed=np.eye(27)-sym-alt
    cycle=permute(3,(1,2,0))
    j=(cycle-cycle.T)/sqrt(3)
    np.testing.assert_allclose(j.T@j,mixed,atol=2e-13)
    np.testing.assert_allclose((cycle+cycle.T)@mixed/2,-mixed/2,atol=2e-13)
    for p in PERMS:
        u=permute(3,p)
        np.testing.assert_allclose(j@u,parity(p)*u@j,atol=2e-13)
    assert abs(np.trace(mixed)-16)<1e-12
    return mixed,j


def one_copy():
    identity=np.eye(3)
    phi=(identity/sqrt(3)).ravel()
    prep=np.kron(identity,phi[:,None])
    half=[]
    for turns in (np.ones(3),np.array([1,1j,-1j])):
        source=(np.diag(turns)/sqrt(3)).ravel()
        other=np.kron(source[:,None],identity)
        k=prep@prep.conj().T+other@other.conj().T
        vals,vecs=np.linalg.eigh(k)
        half.append((vecs*np.exp(1j*3*pi*vals/4))@vecs.conj().T)
    return half,prep


def cube(z):
    t=z.reshape(9,3,3)
    return np.einsum("afi,bgj,chk->abcfghijk",t,t,t).reshape(9,9,9,27,27)


def measured(result,sign):
    return sum((parity(p) if sign else 1)*result.transpose((*p,3,4))
               for p in PERMS)/6


def test_program():
    mixed,j=incoming()
    half,prep=one_copy()
    rotate=np.array([[1,-1j],[-1j,1]])/sqrt(2)
    effects=[np.zeros((27,27),complex) for _ in (0,1)]
    normalized=0.0
    for final,second in enumerate(half):
        # Each path uses the same intermediate reference and three separate sets of matter.
        full=sum(rotate[final,old]*cube(second@first@prep)
                 for old,first in enumerate(half))/sqrt(2)
        for sign in (0,1):
            observed=measured(full,sign)
            array=observed.reshape(-1,27)
            effects[sign]+=array.conj().T@array
            ops=observed.reshape(-1,27,27)@mixed
            if sign:
                # Correction removes the sign intertwiner on the outgoing standard sector.
                ops=j.T@ops
            for p in [(1,0,2),(1,2,0)]:
                u=permute(3,p)
                np.testing.assert_allclose(ops@u,u@ops,atol=1e-12)
        normalized+=np.vdot(full,full).real/27
    assert abs(normalized-1)<1e-12
    eig,basis=np.linalg.eigh(mixed)
    basis=basis[:,eig>.5]
    rows=[]
    for effect in effects+[sum(effects)]:
        physical=basis.conj().T@effect@basis
        spectrum=np.linalg.eigvalsh(physical)
        np.testing.assert_allclose(spectrum[::2],spectrum[1::2],atol=2e-12)
        p=float(spectrum.mean())
        rows.append({"prob_given_standard_input_with_mixed_gauge":round(p,12),
                     "min_gauge_probability":round(max(0,float(spectrum[0])),12),
                     "max_gauge_probability":round(float(spectrum[-1]),12),
                     "joint_with_standard_source_selection_per_three_ready_pairs":round(16*p/27,12)})
    return rows


def calculate():
    r=test_program()
    assert r[1]["prob_given_standard_input_with_mixed_gauge"]>0
    sign=r[1]
    imbalance=sign["max_gauge_probability"]/(sign["min_gauge_probability"]+sign["max_gauge_probability"])
    return {"rows_in_order_trivial_sign_and_both":r,"standard_input_probability":16/27,
            "single_antisymmetric_controlled_cycle_correction_probability":.75,
            "partner_1_probability_in_correlated_gauge_counterexample":round(imbalance,10),
            "unconditional_over_standard_input_with_3_sign_correction_attempts":
                round(r[0]["prob_given_standard_input_with_mixed_gauge"]
                      +(1-4**-3)*sign["prob_given_standard_input_with_mixed_gauge"],10)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=(json.dumps(calculate(),indent=2)+"\n").encode("utf-8")
    out=HERE/"independent_results.json"
    if args.check:
        if result!=out.read_bytes():
            raise SystemExit("stored results differ")
    else:
        out.write_bytes(result)
    print("2073 recoverable permutation sign",hashlib.sha256(result).hexdigest()[:12])
