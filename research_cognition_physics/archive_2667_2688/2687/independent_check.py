"""Adjacent-charge coherences for pure, independent noisy and shared-flip programs."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def verify(a,b):
    assert np.linalg.norm(a-b) < 2e-10


def rounded(x):
    return 0. if abs(x)<1e-10 else round(float(x),9)


def copies(seed,n):
    bank=np.array([[1.]])
    for _ in range(n):
        bank=np.kron(bank,seed)
    return bank


def population(n):
    return np.array([bin(k).count("1") for k in range(2**n)])


def optimal(bank,q,angle):
    size=len(q)
    cross=np.zeros((size,size),complex)
    visibility=0.
    for k in range(1,int(q.max())+1):
        rows=np.flatnonzero(q==k)
        cols=np.flatnonzero(q==k-1)
        block=bank[np.ix_(rows,cols)]
        left, singular, right=np.linalg.svd(block,full_matrices=False)
        visibility+=singular.sum()
        # Singly degenerate/null directions use a fair classical tie break.
        pol=(left*(singular>1e-12))@right
        cross[np.ix_(rows,cols)]=pol
    if size<=16:
        observable=np.block([[np.zeros_like(cross),cross],[cross.conj().T,np.zeros_like(cross)]])
        assert np.max(abs(np.linalg.eigvalsh(observable))) <= 1+1e-10
    phase=np.exp(1j*angle*q)
    moved=phase[:,None]*bank*phase.conj()[None,:]
    coeff=np.trace(moved@cross)
    verify(coeff,visibility*np.exp(-1j*angle))
    effect=np.array([[1.,coeff],[coeff.conjugate(),1.]])/2
    ideal=np.array([[1.,np.exp(-1j*angle)],[np.exp(1j*angle),1.]])/2
    error=(1-visibility)/2
    verify(np.linalg.norm(effect-ideal,2),error)
    # Conditional states of one fixed, normalized Bell mother.
    verify(np.linalg.norm(effect.T/2-ideal.T/2,"nuc"),error)
    return visibility


def run(n,r):
    positive=np.ones((2,2))/2
    negative=np.eye(2)-positive
    ideal=copies(positive,n)
    sign_reversed=copies(negative,n)
    shared=(1+r)*ideal/2+(1-r)*sign_reversed/2
    one=(1+r)*positive/2+(1-r)*negative/2
    independent=copies(one,n)
    q=population(n)
    weights=np.array([math.comb(n,k)/2**n for k in range(n+1)])
    factor=np.sqrt(weights[1:]*weights[:-1]).sum()
    values=[optimal(s,q,.73) for s in (ideal,shared,independent)]
    verify(values[:2],np.array([factor,r*factor]))
    for s in [shared,independent]:
        verify(np.trace(s.reshape(2,2**(n-1),2,2**(n-1)),axis1=1,axis2=3),one)
    assert ((1-r)/2)**n > 0.
    return dict(n=n,ideal_error=rounded((1-values[0])/2),
                shared_sign_error=rounded((1-values[1])/2),
                independent_error=rounded((1-values[2])/2),
                clean_heralded_success=rounded(1-weights.max()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    payload=dict(single_program_visibility=.7, shared_asymptotic_error=.15,
                 mixed_full_rank_exact_conclusive_probability=0,
                 rows=[run(n,.7) for n in (1,2,3,4,6,8)])
    data=(json.dumps(payload,indent=2,allow_nan=False)+"\n").encode("utf-8")
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes()==data
    else:
        path.write_bytes(data)
        print(data.decode("utf-8"))
    print("2687 independent PASS",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
