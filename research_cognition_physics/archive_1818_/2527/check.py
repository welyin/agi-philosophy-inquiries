"""Finite-inventory probabilities, coarse heat Kraus operators, exact partner feedback."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def inventory_pmf(rails, initial, final):
    m=sum(rails[0])
    ri=min(a[q] for a,q in zip(rails,initial))
    rf=min(a[q] for a,q in zip(rails,final))
    factorial={}
    for r in range(ri+1):
        for s in range(rf+1):
            numerator=math.prod(math.perm(a[i],r)*math.perm(a[f],s)
                                for a,i,f in zip(rails,initial,final))
            denominator=math.factorial(r)*math.factorial(s)*math.perm(m,r+s)**3
            factorial[r,s]=F(numerator,denominator)
    pmf={}
    for n in range(ri+1):
        for f in range(rf+1):
            value=sum((-1)**(r+s-n-f)*math.comb(r,n)*math.comb(s,f)*factorial[r,s]
                      for r in range(n,ri+1) for s in range(f,rf+1))
            assert value>=0
            pmf[n,f]=value
    assert sum(pmf.values())==1
    return pmf


def tensor_power(base,n):
    result=np.ones((1,1),dtype=complex)
    for _ in range(n):
        result=np.kron(result,base)
    return result


def gram_test(L, full=False):
    words=np.arange(2**L)
    weights=np.array([int(x).bit_count() for x in words])
    one=np.flatnonzero(weights==1)
    if full:
        pulse=tensor_power((np.eye(2)-1j*np.array([[0,1],[1,0]]))/math.sqrt(2),L)
        columns=pulse[:,one]
    else:
        columns=np.array([[(-1j)**(int(x)^int(y)).bit_count() for y in one] for x in words])/math.sqrt(2**L)
    success=[]
    for t in range(L+1):
        k=columns[weights==t,:]
        gram=k.conj().T@k
        pt=math.comb(L,t)/2**L
        bias=((L-2*t)**2-L)/(L*(L-1))
        exact=pt*((1-bias)*np.eye(L)+bias*np.ones((L,L)))
        np.testing.assert_allclose(gram,exact,atol=1e-12)
        eig=np.linalg.eigvalsh(gram)
        if np.ptp(eig)<1e-13 and eig[0]>1e-13:
            success.append(t)
    if full:
        assert L==4 and success==[1,3]
        p=np.diag((weights==1).astype(float))
        reflection=np.eye(16)-2*p
        amplifier=-pulse@reflection@pulse.conj().T@reflection@pulse
        d=np.eye(4)-np.ones((4,4))/2
        np.testing.assert_allclose(amplifier[:,one],np.eye(16)[:,one]@d,atol=1e-12)
        flip=tensor_power(-1j*np.array([[0,1],[1,0]]),L)
        for t in success:
            k=np.diag((weights==t).astype(float))@columns
            if t==3:
                k=flip@k
            np.testing.assert_allclose(amplifier@k,.5*np.eye(16)[:,one],atol=1e-12)
    return success


def calculate(cfg):
    old=json.loads((HERE/cfg["source"]).read_text(encoding="utf-8"))
    pmf=inventory_pmf(old["counts_012"],old["active_i"],old["active_f"])
    acceptance=float(pmf[3,1])
    entropy=0.
    ambiguity=0.
    for (n,f),p in pmf.items():
        l=n+f
        d=math.comb(l,f)
        entropy+=float(p)*(l*math.log(2)-math.log(d))
        if d>1:
            ambiguity+=float(p)
    for l in range(2,9):
        got=gram_test(l,full=(l==4))
        assert got==[t for t in range(l+1) if (l-2*t)**2==l]
    allowed={str(l):[t for t in range(l+1) if (l-2*t)**2==l] for l in range(2,34) if math.isqrt(l)**2==l}
    success=F(0)
    for t in range(5):
        p=F(math.comb(4,t),16)
        success+=p*min(F((4-2*t)**2,4),F(4*t*(4-t),4*3))
    assert success==F(1,2)
    return {
        "round":2527,
        "original_inventory_probability_F1_L4":acceptance,
        "real_plus_two_receipt_and_partner_return_per_start":acceptance/4,
        "any_permitted_F1_L4_receipt_and_return_per_start":acceptance/2,
        "optimal_L4_exact_partner_return_given_total_public":str(success),
        "allowed_nontrivial_dimension_to_final_f_counts":allowed,
        "raw_original_ambiguous_component_probability":round(ambiguity,14),
        "mean_material_entropy_increase_full_occupation_read_nats":round(entropy,14),
        "mean_material_entropy_increase_full_occupation_read_bits":round(entropy/math.log(2),14),
        "entropy_nats_L4_F1_full_raw_read":round(math.log(4),14),
        "conditional_L4_positive_receipt_material_changes_before_restore_in_gap_units":[-2,2,2,-2],
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    raw=(json.dumps(result,indent=2,sort_keys=True)+"\n").encode()
    dest=HERE/"results.json"
    if args.check:
        if json.loads(dest.read_bytes())!=json.loads(raw):
            raise SystemExit("2527 result mismatch")
    else:
        dest.write_bytes(raw)
    print("2527 main",hashlib.sha256(raw).hexdigest()[:12])
