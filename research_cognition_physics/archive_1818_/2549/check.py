"""Finite blocks, explicit Markov extension, entropy and a distant-pair witness."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def word_mass(k,t,p):
    return (p**k*(1-p)**(t-k)+(1-p)**k*p**(t-k))/2


def H(t,p):
    return -sum(math.comb(t,k)*v*math.log(v) for k in range(t+1) if (v:=word_mass(k,t,p))>0)


def transition(word,t,p):
    return word_mass(word.bit_count()+1,t+1,p)/word_mass(word.bit_count(),t,p)


def kernel(t,p):
    size=2**t
    K=np.zeros((size,size))
    for word in range(size):
        v=transition(word,t,p)
        for x,prob in enumerate([1-v,v]):
            K[word,(2*word+x)%size]+=prob
    stationary=np.array([word_mass(s.bit_count(),t,p) for s in range(size)])
    assert np.allclose(stationary@K,stationary)
    return stationary,K


def correlation(t,p,distances):
    if not t:
        return [0. for _ in distances]
    pi,K=kernel(t,p)
    signs=np.array([2*(i%2)-1 for i in range(len(pi))],dtype=float)
    cov=signs.copy()
    results={0:1.0}
    for lag in range(1,max(distances)+1):
        cov=K@cov
        results[lag]=float((pi*signs)@cov)
    return [results[lag] for lag in distances]


def enumerate_case(n,r,p):
    t=r-1
    epochs=[{} for _ in range(n-r+1)]
    weights=[]
    for w in itertools.product([0,1],repeat=n):
        mass=word_mass(sum(w[:t]),t,p)
        for i in range(t,n):
            bits=w[i-t:i]
            prev=sum(x*2**j for j,x in enumerate(reversed(bits)))
            up=transition(prev,t,p)
            mass*=up if w[i] else 1-up
        weights.append(mass)
        for i in range(n-r+1):
            block=w[i:i+r]
            epochs[i][block]=epochs[i].get(block,0.)+mass
    assert np.isclose(sum(weights),1.)
    assert all(np.isclose(v,word_mass(sum(w),r,p)) for group in epochs for w,v in group.items())
    entropy=-np.dot(weights,np.log(weights))
    assert np.isclose(entropy,H(t,p)+(n-t)*(H(r,p)-H(t,p)))
    return round(float(entropy),9)


def solve():
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    rows=[]
    for u in cfg["polarizations"]:
        p=(1+u)/2
        pure_axis=-p*math.log(p)-(1-p)*math.log(1-p)
        for r in cfg["local_block_sizes"]:
            rate=H(r,p)-H(r-1,p)
            assert rate>pure_axis
            entry={"u":round(u,9),"max_contiguous_width":r,
                   "conditional_entropy_rate":round(rate,10),
                   "per_spin_work_ceiling_over_kT":round(math.log(2)-rate,10),
                   "unavailable_per_spin_at_least_over_kT":round(rate-pure_axis,10)}
            if r<=6:
                distances=[1,2,5,14,40]
                c=correlation(r-1,p,distances)
                for l,val in zip(distances,c):
                    if l<r:
                        assert np.isclose(val,u*u)
                if r==2:
                    assert np.allclose(c,[(u*u)**l for l in distances])
                entry["distance"]=distances
                entry["alternative_spin_dot_products"]=list(map(lambda x: round(x,9),c))
                entry["true_all_separations"]=round(u*u,9)
            rows.append(entry)
    return {"examples":rows,"explicit_classical_entropy_n9_r3":enumerate_case(9,3,.8)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=(json.dumps(solve(),indent=2)+"\n").encode()
    file=HERE/"results.json"
    if parser.parse_args().check:
        assert file.read_bytes()==data
        print("2549 main",hashlib.sha256(data).hexdigest()[:12])
    else:
        file.write_bytes(data)
