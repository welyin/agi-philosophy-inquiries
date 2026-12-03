"""Predict multichannel thermal counting from single and pair calibration."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def calibration(u):
    m=len(u)
    out={((),()):1.0}
    for i,j in itertools.product(range(m),repeat=2):
        out[((i,),(j,))]=abs(u[i,j])**2
    pairs=list(itertools.combinations(range(m),2))
    for a,b in pairs:
        for i,j in pairs:
            direct=u[a,i]*u[b,j]
            crossed=u[a,j]*u[b,i]
            coincidence=abs(direct+crossed)**2
            out[((a,b),(i,j))]=2*(abs(direct)**2+abs(crossed)**2)-coincidence
    return out


def minor_probability(i,j,table,m):
    # Both are fixed by normalization, even if their measured entries are noisy.
    if not i or len(i)==m:
        return 1.0
    if len(i)<=2:
        return table[(i,j)]
    ic=tuple(x for x in range(m) if x not in i)
    jc=tuple(x for x in range(m) if x not in j)
    return table[(ic,jc)]


def generate(table,q,x,y):
    m=len(q)
    denominator=0j
    for k in range(m+1):
        subsets=list(itertools.combinations(range(m),k))
        for i in subsets:
            by=math.prod(y[a] for a in i)
            for j in subsets:
                denominator+=(-1)**k*by*math.prod(q[b]*x[b] for b in j)*minor_probability(i,j,table,m)
    return math.prod(1-q)/denominator


def hadamard(phi):
    d=np.exp(1j*phi)
    return np.array([[1,1,1,1],[1,d,-1,-d],[1,-1,1,-1],[1,-d,-1,d]],complex)/2


def fock_check(u,occ,cutoff):
    m=len(u)
    ratio=occ/(1+occ)
    x=np.array([.7,.5,.8,.95])
    y=np.array([.61,.9,.84,.75])
    brute=0.
    mass=0.
    for count in range(cutoff+1):
        tuples=list(itertools.combinations_with_replacement(range(m),count))
        perms=list(itertools.permutations(range(count)))
        for entry in tuples:
            n=np.bincount(entry,minlength=m) if entry else np.zeros(m,int)
            w=math.prod(1-ratio)*math.prod(ratio**n)
            mass+=w
            row=0.
            for outcome in tuples:
                v=np.bincount(outcome,minlength=m) if outcome else np.zeros(m,int)
                perm=sum(math.prod(u[outcome[a],entry[pi[a]]] for a in range(count)) for pi in perms)
                prob=abs(perm)**2/math.prod(math.factorial(int(k)) for k in (*n,*v))
                row+=prob*math.prod(y**v)
            brute+=w*math.prod(x**n)*row
    predicted=generate(calibration(u),ratio,x,y)
    assert abs(predicted.imag)<1e-12 and -1e-12<=predicted.real-brute<=1-mass+1e-12
    return round(1-mass,12)


def compute(cfg):
    rng=np.random.default_rng(cfg["rng_seed"])
    for m in cfg["tested_mode_counts"]:
        u=np.linalg.qr(rng.normal(size=(m,m))+1j*rng.normal(size=(m,m)))[0]
        table=calibration(u)
        q=np.linspace(.04,.37,m)
        if m<=2:
            # The finite-error bound in proof.md excludes the empty and full minors.
            # Check those entries are ignored, while a nontrivial minor still contributes.
            noisy=table.copy()
            full=tuple(range(m))
            noisy[((),())]=.999
            noisy[(full,full)]=1.001
            assert minor_probability((),(),noisy,m)==1.0
            assert minor_probability(full,full,noisy,m)==1.0
            delta=1e-6
            if m==2:
                noisy[((0,),(0,))]+=delta
            x_phase=np.exp(1j*np.arange(1,m+1)*.3)
            y_phase=np.exp(1j*np.arange(1,m+1)*.4)
            change=abs(generate(noisy,q,x_phase,y_phase)-generate(table,q,x_phase,y_phase))
            bound=0. if m==1 else 2*sum(q)*delta
            assert change<=bound/(math.prod(1-q)-bound)
            if m==2:
                assert change>0.
        for _ in range(5):
            x,y=np.exp(1j*rng.uniform(-2,2,size=(2,m)))
            actual=generate(table,q,x,y)
            direct=math.prod(1-q)/np.linalg.det(np.eye(m)-np.diag(y)@u@np.diag(q*x)@u.conj().T)
            assert abs(actual-direct)<1e-12
        # Squared complementary minors even if some entries vanish.
        for v in (u,np.eye(m)):
            tbl=calibration(v)
            for k in range(m+1):
                sets=list(itertools.combinations(range(m),k))
                for i,j in itertools.product(sets,repeat=2):
                    assert abs(minor_probability(i,j,tbl,m)-abs(np.linalg.det(v[np.ix_(i,j)]))**2)<1e-12
    occ=np.array(cfg["holdout_occupation"])
    rows=[]
    for phase in cfg["phase_over_pi"]:
        u=hadamard(math.pi*phase)
        assert np.allclose(abs(u)**2,.25)
        cov=abs((u@np.diag(occ)@u.conj().T)[0,1])**2
        signed=cov-.25*sum(occ[:2]*(1+occ[:2]))
        coincidence=abs(u[0,0]*u[1,1]+u[0,1]*u[1,0])**2
        rows.append(dict(phase_over_pi=phase,pair_split_probability=round(coincidence,12),
                         output_covariance=round(cov,12),signed_exchange_covariance=round(signed,12)))
    tail=fock_check(hadamard(.71),np.array(cfg["small_fock_test_occupation"]),cfg["fock_total_cutoff"])
    return dict(round=2456,verified_modes=cfg["tested_mode_counts"],holdout=rows,
                four_photon_truncation_missing_input_probability=tail)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    replay=parser.parse_args().check
    result=compute(json.loads((HERE/"inputs.json").read_bytes()))
    dest=HERE/"results.json"
    if dest.exists() or replay:
        assert json.loads(dest.read_bytes())==result
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2456 primary",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
