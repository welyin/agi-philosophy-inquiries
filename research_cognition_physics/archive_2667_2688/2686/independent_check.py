"""Independent finite-cutoff check for K complete phase actions on K old partners."""

import argparse
from fractions import Fraction
import hashlib
import json
from math import comb, exp, lgamma, log, pi
from pathlib import Path

import numpy as np


def bounds(n,k):
    weights=[comb(n,l) for l in range(n+1)]
    fourier=sum(min(weights[l],weights[l+k]) for l in range(n-k+1))
    first_hit=sum(v*(int(2*l-n>=k)+int(2*l-n>k)) for l,v in enumerate(weights))
    counts={0:1}
    successes=0
    for length in range(1,n+1):
        updated={}
        for position,multiplicity in counts.items():
            for next_pos in (position-1,position+1):
                if next_pos==k:
                    successes+=multiplicity*2**(n-length)
                else:
                    updated[next_pos]=updated.get(next_pos,0)+multiplicity
        counts=updated
    assert fourier==first_hit==successes
    return Fraction(fourier,2**n)


def verify_business(n,k,theta):
    d=2**k
    p=np.array([1.,np.exp(1j*theta)])/np.sqrt(2)
    bit=np.array([[(i>>j)&1 for i in range(d)] for j in range(k)])
    old=np.eye(d,dtype=complex)/np.sqrt(d)
    ideal=np.exp(1j*theta*bit.sum(axis=0))[:,None]*old
    success, failure = [],[]

    def act(data,attempt,site,progress):
        if site==k:
            amplitude=np.vdot(ideal,data)
            assert np.linalg.norm(data-amplitude*ideal)<2.e-12
            success.append(abs(amplitude)**2)
            return
        if attempt==n:
            failure.append(np.vdot(data,data).real)
            return
        for flag in (0,1):
            branch=p[bit[site]^flag,None]*data
            advanced=progress+1-2*flag
            if advanced==1:
                act(branch,attempt+1,site+1,0)
            else:
                act(branch,attempt+1,site,advanced)
    act(old,0,0,0)
    assert abs(sum(success)+sum(failure)-1)<2.e-12
    assert abs(sum(success)-float(bounds(n,k)))<2.e-12
    return dict(K=k,n=n,theta=theta,success_prefixes=len(success),
                incomplete_prefixes=len(failure),exact_success=str(bounds(n,k)))


def run():
    for n in range(31):
        for k in range(1,8):
            bounds(n,k)
    tails=[]
    for n in (100,1000,10000):
        k=3
        fail=sum(exp(lgamma(n+1)-lgamma(l+1)-lgamma(n-l+1)-n*log(2))
                 for l in range((n-k+1)//2,(n+k-1)//2+1))
        scaled=fail*np.sqrt(n)/(k*np.sqrt(2/pi))
        assert abs(scaled-1)<0.03
        tails.append(dict(n=n,K=k,failure_times_sqrt_n_over_asymptotic=round(scaled,7)))
    return dict(round=2686,all_exact_integer_checks=217,
                K2_n2=str(bounds(2,2)),K2_n8=str(bounds(8,2)),K3_n8=str(bounds(8,3)),
                verified_window=[verify_business(8,k,theta) for k in (1,2,3)
                                 for theta in (0.271,1.93)],tails=tails)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run()
    payload=json.dumps(result,indent=2)+"\n"
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        if json.loads(path.read_text(encoding="utf8"))!=result:
            raise SystemExit("2686 independent replay differs")
    else:
        path.write_text(payload,encoding="utf8")
    print("2686 independent PASS",hashlib.sha256(payload.encode()).hexdigest()[:12])
