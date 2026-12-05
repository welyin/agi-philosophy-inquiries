"""Check the named reversible compiler and the operational Gibbs criterion."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


def single_swap(word, battery, site, high, low, capacity):
    arr=list(word)
    jump=high-low
    before=sum(arr)+battery
    if arr[site]==high and battery+jump<=capacity:
        arr[site],battery=low,battery+jump
    elif arr[site]==low and battery>=jump:
        arr[site],battery=high,battery-jump
    assert sum(arr)+battery==before
    return tuple(arr),battery


def sequence(word,m):
    out=[]
    for i,letter in enumerate(word):
        if letter==m:
            out.append((i,m,1))
        if letter:
            out.append((i,1,0))
    return out


def deposit(word,bat,procedure,capacity):
    for site,high,low in procedure:
        word,bat=single_swap(word,bat,site,high,low,capacity)
    return word,bat


def test_compiler(x,y,m):
    levels=(0,1,m)
    capacity=m+1
    words=list(itertools.product(levels, repeat=len(x)))
    seq={0:[],1:sequence(x,m),2:sequence(y,m)}
    target=(x,y)
    angle=.63
    rot=np.array([[np.cos(angle),-1j*np.exp(.41j)*np.sin(angle)],
                  [-1j*np.exp(-.41j)*np.sin(angle),np.cos(angle)]])
    for w0 in words:
        tag=1 if w0==x else (2 if w0==y else 0)
        word,bat=deposit(w0,0,seq[tag],capacity)
        if tag:
            assert not any(word) and bat==sum(x)==sum(y)
        for t in ((1,2) if tag else (0,)):
            amplitude=rot[t-1,tag-1] if tag else 1
            out,energy=deposit(word,bat,reversed(seq[t]),capacity)
            tagout=t^(1 if out==x else (2 if out==y else 0))
            assert tagout==energy==0
            if tag:
                assert out==target[t-1] and abs(amplitude)>0
            else:
                assert out==w0 and amplitude==1
    return len(words)


def test_threshold(m):
    types={}
    for k in range(1,m+1):
        blocks={}
        for n1 in range(k+1):
            for nh in range(k-n1+1):
                blocks.setdefault(n1+m*nh,[]).append((n1,nh))
        mixed=[key for key,vals in blocks.items() if len(vals)>1]
        assert (not mixed) if k<m else (mixed==[m])
        types[k]=mixed
    return types


def run():
    rows=[]
    rng=np.random.default_rng(2739)
    for m in (3,4,5):
        tests=test_compiler((m,)+(0,)*(m-1),(1,)*m,m)
        for i,j in itertools.combinations((0,1,m),2):
            tests+=test_compiler((i,j),(j,i),m)
        multi=test_threshold(m)
        data=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
        rho=data@data.conj().T
        rho/=np.trace(rho)
        p0,p1,ph=rho.diagonal().real
        r=p1/p0
        g=np.array([1,r,r**m]);g/=g.sum()
        residual=p1**m-ph*p0**(m-1)
        assert np.isclose(np.abs(np.diag(rho).real-g).sum()/2,
                          (1-g[-1])*abs(residual)/p0**(m-1))
        distance=np.abs(np.linalg.eigvalsh(rho-np.diag(g))).sum()/2
        coherence=sum(abs(rho[i,j]) for i,j in itertools.combinations(range(3),2))
        assert distance<=coherence+(1-g[-1])*abs(residual)/p0**(m-1)+1e-13
        for beta in (-.56,0.,.73):
            pop=np.exp(-beta*np.array([0,1,m]));pop/=pop.sum()
            assert abs(pop[1]**m-pop[2]*pop[0]**(m-1))<1e-12
        rows.append({"m":m,"all_cargo_basis_compilations":tests,
                     "degenerate_count_change_at_m_copies":multi[m],
                     "joint_distance_to_gibbs":round(float(distance),10)})
    # Same marginals but a common hidden label on all copies makes all tested words absent.
    p=np.array([.5,.3,.2]); m=3
    assert not np.isclose(p[1]**m,p[2]*p[0]**(m-1))
    return {"round":2739,"compiler_and_multiplicity":rows,
            "shared_label_counterexample_local_iid_residual":round(float(p[1]**m-p[2]*p[0]**(m-1)),10),
            "shared_label_counterexample_actual_all_probe_fluxes":0}


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    p=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert raw==p.read_bytes()
    else:
        p.write_bytes(raw)
    print("2739 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
