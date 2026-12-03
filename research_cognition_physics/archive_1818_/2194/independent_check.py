"""Minimum purification capacity of a closed energy shell for product cold outputs."""
import argparse
from fractions import Fraction
from math import comb
import json
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent
P = Fraction(1,5)


def missing_weight(m, capacity):
    return sum(max(comb(m,k)-capacity,0)*P**k*(1-P)**(m-k) for k in range(m+1))


def first_acceptable(m, tolerance):
    lo, hi = 1, comb(m,m//2)
    while lo < hi:
        middle=(lo+hi)//2
        if missing_weight(m,middle)<=tolerance:
            hi=middle
        else:
            lo=middle+1
    return lo


def shell_fixture(m, capacity):
    # Each column is an orthogonal state of the rest of the closed whole.
    full = np.zeros((2**m,(m+1)*capacity),complex)
    for k in range(m+1):
        words=[x for x in range(2**m) if x.bit_count()==k]
        n=len(words)
        d=min(n,capacity)
        amplitude=np.sqrt(float(P**k*(1-P)**(m-k))/d)
        for j,word in enumerate(words):
            for key in range(d):
                full[word,k*capacity+key]=amplitude*np.exp(2j*np.pi*j*key/n)
    return full@full.conj().T


def compute():
    m=4
    q=np.array([float(P**x.bit_count()*(1-P)**(m-x.bit_count())) for x in range(2**m)])
    pair_minus=np.array([0,1,-1,0])/np.sqrt(2)
    probe=np.kron(np.outer(pair_minus,pair_minus),np.eye(4))
    rows={}
    for cap in (1,2,3,5,6):
        rho=shell_fixture(m,cap)
        np.testing.assert_allclose(np.diag(rho),q,atol=2e-15)
        tv=sum(abs(np.linalg.eigvalsh(rho-np.diag(q))))/2
        assert abs(tv-float(missing_weight(m,cap)))<1e-12
        rows[str(cap)]=str(missing_weight(m,cap))
    symmetric=shell_fixture(m,1)
    assert abs(np.trace(probe@symmetric))<1e-13
    flip=np.kron(np.diag([1.,-1.]),np.eye(8))
    assert np.isclose(np.trace(probe@flip@symmetric@flip),8/25)
    assert np.isclose(np.trace(probe@np.diag(q)),.16)
    return {"four_outputs_distance_by_extra_states_per_energy":rows,
            "first_pair_antisymmetric_probability":{"symmetric_single_ladder_fixture":0,
                 "same_ladder_with_local_sign_on_first_cold_sample":8/25,"true_product":.16},
            "minimum_uniform_capacity":{str(n):{
                "exact":comb(n,n//2), "one_percent_trace_distance":first_acceptable(n,Fraction(1,100))}
                for n in (4,8,16,32)}}


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    data=compute()
    if args.check:
        assert data==json.loads((HERE/"independent_results.json").read_bytes())
        print("2194 verified sharp energy-resolved purification cost, exact bit records and differing singlet return")
    else:
        print(json.dumps(data,indent=2))
