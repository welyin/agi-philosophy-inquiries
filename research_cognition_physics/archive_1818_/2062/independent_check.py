"""Exact effect of two independent heat registers and arbitrary two-qutrit fuel."""
from fractions import Fraction as F
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ID = np.eye(81, dtype=np.int64)
I9 = np.eye(9, dtype=np.int64)
q = np.eye(3, dtype=np.int64).ravel()
THREE_P = np.outer(q, q)
THREE_WIDE_P = np.kron(THREE_P, I9)
S = I9.reshape(3, 3, 9).swapaxes(0, 1).reshape(9, 9)
STEP_DEN = 7 * 72**2


def adjoint(numerator, which):
    """Multiply one Heisenberg update by 7*72**2; every entry is an exact integer."""
    swap = ID.reshape([3]*4+[81]).swapaxes(0, which).reshape(81, 81)
    v = (3*ID - THREE_WIDE_P) @ swap @ THREE_WIDE_P
    # normalized partial isometry V=v/sqrt(72), including inactive sectors
    assert np.array_equal(v.T@v, 24*THREE_WIDE_P)
    left = 72*ID - v@v.T
    right = 72*ID - v.T@v
    return 5*(left@numerator@left + 72*v@numerator@v.T) + 2*(
        right@numerator@right + 72*v.T@numerator@v)


def contract(numerator, denominator, p):
    density = 8*p.numerator*THREE_P + (p.denominator-p.numerator)*(3*I9-THREE_P)
    den = denominator*24*p.denominator
    part = np.einsum("ba,aibj->ij", density, numerator.reshape(9,9,9,9))
    # Compare every entry (including phases of arbitrary input states) with aI+bS.
    ai, bi = int(part[1,1]), int(part[1,3])
    assert np.array_equal(part, ai*I9+bi*S)
    return F(ai,den), F(bi,den)


def physical_supply():
    whole=np.eye(9).ravel()/3
    pair=whole.reshape(9,9)
    for sign,rate in ((1,F(2,3)),(-1,F(1,3))):
        selector=(I9+sign*S)/2
        kept=pair@selector.T
        density=kept@kept.T
        np.testing.assert_allclose(density,selector/9,atol=1e-13)
        np.testing.assert_allclose(np.trace(density),float(rate),atol=1e-13)
        conditioned=density.reshape(3,3,3,3)/float(rate)
        for a,b in ((0,2),(1,3)):
            np.testing.assert_allclose(np.trace(conditioned,axis1=a,axis2=b),np.eye(3)/3,atol=1e-13)
    qplus=(I9+S)/12
    qminus=(I9-S)/6
    np.testing.assert_allclose((2*qplus+qminus)/3,I9/9)


def check_energy():
    eye=np.eye(27)
    p=np.kron(THREE_P/3,np.eye(3))
    v=(eye-p)@eye.reshape(3,3,3,27).swapaxes(0,2).reshape(27,27)@p*3/np.sqrt(8)
    u=np.block([[eye-v@v.T,-1j*v],[-1j*v.T,eye-v.T@v]])
    h=np.kron(np.eye(2),eye-p)+np.kron(np.diag([0,1]),eye)
    np.testing.assert_allclose(u.conj().T@u,np.eye(54),atol=1e-12)
    np.testing.assert_allclose(u@h,h@u,atol=1e-12)


def run():
    physical_supply()
    check_energy()
    settle=F(5,21)
    r1=adjoint(THREE_WIDE_P,3)
    r2=adjoint(r1,2)
    rows={}
    for p in (F(0),F(1),settle):
        ai,bi=contract(r2,3*STEP_DEN**2,p)
        one_a,one_b=contract(r1,3*STEP_DEN,p)
        # Isotropic isolated input makes one-step effect scalar, even if its local
        # incoming state is not maximally mixed. Remote partners still untouched.
        assert one_b==0
        assert one_a==(1-F(2,7))*p+F(5,56)*(1-p)
        branch={}
        for label,s in (("symmetric",F(1)),("antisymmetric",F(-1)),
                        ("independent",F(1,3)),("separable_orthogonal_labels",F(0))):
            later=ai+bi*s
            branch[label]={"p2":str(later),"second_heat_register_gain_over_gap":str(later-one_a),
                      "blind_receiver_recoil":str(F(8,9)*later)}
        rows[str(p)]={"p1":str(one_a),"a":str(ai),"b":str(bi),"branches":branch}
    item=rows[str(settle)]
    assert F(item["branches"]["independent"]["p2"])==settle
    alpha,beta=F(item["a"]),F(item["b"])
    assert beta<0
    prior=F(3,8)**3*F(21,32)
    return {"exact_two_collision_effects":rows,"stationary_independent_recoil":str(F(8,9)*settle),
        "separable_recoil_sharp_min_max":[str(F(8,9)*(alpha+beta)),str(F(8,9)*alpha)],
        "antisymmetric_recoil_minus_separable_max":str(-F(8,9)*beta),
        "heralded_eligible_per_three_ready_roots_symmetric_antisymmetric":[str(prior*F(2,3)),str(prior/3)]}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check",action="store_true")
    data=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if ap.parse_args().check:
        if path.read_bytes().replace(b"\r\n",b"\n")!=data:raise SystemExit("two-collision coefficients differ")
    else:path.write_bytes(data)
    print("2062 correlated fuel",hashlib.sha256(data).hexdigest()[:12])
