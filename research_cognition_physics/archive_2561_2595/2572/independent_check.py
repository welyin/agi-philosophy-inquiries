"""Exact six-qutrit Gram and all balanced public address partitions."""
import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import itertools
import json
import math
from pathlib import Path


def epsilon(word, sites):
    triple=[word[i] for i in sites]
    if len(set(triple))!=3:
        return 0
    return (-1)**sum(triple[i]>triple[j] for i,j in ((0,1),(0,2),(1,2)))


def multiply(a,b):
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]


def char_coefficients(a):
    """Newton identities with integer traces and exact divisions."""
    n=len(a)
    traces=[]
    coefs=[1]
    power=a
    for k in range(1,n+1):
        traces.append(sum(power[i][i] for i in range(n)))
        value=-sum(c*t for c,t in zip(coefs,reversed(traces)))
        assert value%k==0
        coefs.append(value//k)
        power=multiply(power,a)
    return tuple(coefs)


def build():
    sites=set(range(6))
    addresses=[(0,)+a for a in itertools.combinations(range(1,6),2)]
    physical=list(itertools.product(range(3),repeat=6))
    columns=[]
    for s in addresses:
        comp=tuple(sorted(sites-set(s)))
        amp=[epsilon(w,s)*epsilon(w,comp) for w in physical]
        assert sum(x*x for x in amp)==36
        columns.append(amp)
    scaled=[]
    for a in columns:
        row=[]
        for b in columns:
            numerator=sum(x*y for x,y in zip(a,b))
            assert numerator%12==0
            row.append(numerator//12)  # 3 times normalized Gram
        scaled.append(row)
    identity=[[6*x for x in row] for row in scaled]
    assert multiply(scaled,scaled)==identity
    assert all(scaled[i][i]==3 for i in range(10))
    assert all(abs(scaled[i][j])==1 for i in range(10) for j in range(i))
    polys=Counter()
    examples={}
    for others in itertools.combinations(range(1,10),4):
        s=(0,)+others  # record one representative from each complementary pair
        a=[[scaled[i][j] if i!=j else 0 for j in s] for i in s]
        chars=char_coefficients(a)
        polys[chars]+=1
        examples.setdefault(chars,s)
    five=(1,0,-10,0,25,0)
    one=(1,0,-10,4,17,-12)
    two=(1,0,-10,-4,17,12)
    assert polys=={five:36,one:45,two:45}
    eta_best=1-math.sqrt(5)/3
    eta_other=(5-math.sqrt(17))/12
    return {"round":2572,"addresses_zero_based":addresses,
            "gram_times_three_in_physical_site_order":scaled,
            "address_prior_skewed":["19/100"]+["9/100"]*9,
            "skewed_source_acceptance_eigenvalues":["9/50","7/25"],
            "balanced_five_address_public_partitions":[
                {"charpolynomial_of_three_gram_minus_three_identity":c,
                 "count":polys[c],"example_address_indices":examples[c]} for c in (five,one,two)],
            "conditional_exact_partner_return_for_best_36":round(eta_best,10),
            "conditional_exact_partner_return_for_other_90":round(eta_other,10),
            "best_joint_success_per_original_launch":round(eta_best/5,10),
            "full_public_address_conditional_Bell_fidelity":str(F(1,5)),
            "original_launch_probability_jointly_accepted_and_Bell_return_after_full_public_address":str(F(1,25))}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    raw=(json.dumps(build(),indent=2)+"\n").encode()
    name=Path(__file__).with_name("independent_results.json")
    if p.parse_args().check:
        if raw!=name.read_bytes():
            raise SystemExit("saved results mismatch")
    else:
        name.write_bytes(raw)
    print("2572 independent",hashlib.sha256(raw).hexdigest()[:12])
