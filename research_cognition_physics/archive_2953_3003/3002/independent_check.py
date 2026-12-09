"""Retain both source spins and the recipient, split active/spectator transport, and read a clamp."""
import argparse
import functools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
GEO=json.loads((HERE.parent/"2997"/"inputs.json").read_text(encoding="utf-8"))
MEMORY=8   # Ordered A, W, B; W never discarded.
PORT=24    # 2 active + 1 spectator color, times A,W,B.


def swap(n,i,j):
    word=np.arange(2**n)
    left,right=n-1-i,n-1-j
    flip=((word>>left)^(word>>right))&1
    return np.eye(2**n)[word^(flip<<left)^(flip<<right)]


S_AW=(np.eye(8)-swap(3,0,1))/2
S_WB=(np.eye(8)-swap(3,1,2))/2


def prepared(n,label):
    pw=15/18
    initial=(pw*S_AW+(1-pw)*(np.eye(8)-S_AW)/3)/2
    w=S_WB+(1j)**n*(np.eye(8)-S_WB)
    rho=w@initial@w.conj().T
    colors={"all":[1/3]*3,"active":[.5,.5,0],"spectator":[0,0,1]}[label]
    return np.kron(np.diag(colors),rho)


def seam(index):
    # Active target, A, W, B; opposite branch does not touch any participant.
    s=(np.eye(16)-swap(4,0,index))/2
    m=np.zeros((PORT,PORT),complex)
    m[:16,:16]=s+1j*(np.eye(16)-s)
    m[16:,16:]=-1j*np.eye(8)
    return m


def site(j):
    return slice(j*PORT,(j+1)*PORT)


@functools.lru_cache(maxsize=None)
def graph(e):
    h=np.zeros((5*PORT,5*PORT),complex)
    hp=np.zeros_like(h)
    for (a,b),m in zip(GEO["bonds"],[np.eye(PORT),np.eye(PORT),seam(1),np.eye(PORT),np.eye(PORT),seam(3)]):
        weight=1+.01*e if (a,b)==(0,1) else 1.
        h[site(b),site(a)]=-weight*m
        h[site(a),site(b)]=-weight*m.conj().T
        if (a,b)==(0,1):
            hp[site(b),site(a)]=-.01*m
            hp[site(a),site(b)]=-.01*m.conj().T
    en,v=np.linalg.eigh(h)
    return h,hp,en,v


@functools.lru_cache(maxsize=None)
def propagator(e,time):
    _,_,en,v=graph(e)
    return (v*np.exp(-1j*en*time))@v[site(1)].conj().T


@functools.lru_cache(maxsize=None)
def force_operator(e,time):
    _,hp,en,v=graph(e)
    gap=en[:,None]-en[None,:]
    kernel=time*np.exp(.5j*time*gap)*np.sinc(.5*time*gap/np.pi)
    force=v.conj().T@(-hp)@v
    return v[site(1)]@(force*kernel)@v[site(1)].conj().T


def reg(op,rho):
    return float(np.trace(op@rho).real)


def series(e,rho):
    h=graph(e)[0]
    y=np.eye(len(h))[:,site(1)].astype(complex)
    powers=[y]
    for n in range(1,9):
        powers.append(-1j*(h@powers[-1])/n)
    coeff={}
    for j in (3,4):
        mats=[p[site(j)] for p in powers]
        coeff[j]=[sum(np.trace(mats[a]@rho@mats[k-a].conj().T).real for a in range(k+1)) for k in range(9)]
    return np.array(coeff[4])-np.array(coeff[3]), coeff[3]


def records(n,label,e=.075,time=3):
    rho=prepared(n,label)
    walk=propagator(e,time)
    aw=np.kron(np.eye(3),S_AW)
    previous=reg(aw,rho)
    out={}
    for j in (3,4):
        m=walk[site(j)]
        block=m@rho@m.conj().T
        probability=reg(np.eye(PORT),block)
        joint=reg(aw,block)
        out[str(j)]={"arrival":probability,"arrival_and_final_AW_singlet":joint,
                     "AW_given_arrival":joint/probability}
    ptr={}
    for half in (.075,.005):
        before,after=propagator(e-half,time),propagator(e+half,time)
        joint=after@rho@before.conj().T
        ptr[str(half)]={str(j):float(np.trace(joint[site(j),site(j)]).imag/(2*half)) for j in range(5)}
        ptr[str(half)]["all"]=float(np.trace(joint).imag/(2*half))
    delta,site3=series(e,rho)
    expected={"all":-1/18,"active":-.25,"spectator":1/3}[label]*(1+.01*e)**2
    assert np.max(abs(delta[:5]))<1e-12 and abs(delta[5]-expected)<1e-12
    force=reg(force_operator(e,time),rho)
    assert abs(ptr["0.005"]["all"]-force)<5e-9
    return {"initial_AW_singlet":previous,"ports":out,"exact_total_impulse":force,
            "pointer_all_and_exits":ptr,"Taylor_P4_minus_P3_order5":float(delta[5]),
            "Taylor_P3_order6":float(site3[6])}


def compute():
    cases={str(n):{label:records(n,label) for label in ("all","active","spectator")} for n in (0,1,2)}
    neutral=np.repeat(np.array([1,1j,-1,1j,-1]),8)
    indices=[p*PORT+c for p in range(5) for c in range(16,24)]
    for e in (0.,.075,.15):
        h=graph(e)[0][np.ix_(indices,indices)]
        gauge=neutral.conj()[:,None]*h*neutral[None,:]
        assert np.max(abs(gauge.real))+np.max(abs(gauge+gauge.T))<1e-12
    for n in (0,1,2):
        row=cases[str(n)]
        for j in ("3","4"):
            spec=row["spectator"]["ports"][j]["arrival"]
            a=row["active"]["ports"][j]["arrival"]
            assert abs(spec-cases["0"]["spectator"]["ports"][j]["arrival"])<1e-12
            assert abs(row["all"]["ports"][j]["arrival"]-(spec+2*a)/3)<1e-12
    return {"midstrain_T3_with_AWB_retained":cases}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=4e-11)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    f=p.add_mutually_exclusive_group(required=True)
    f.add_argument("--write",action="store_true")
    f.add_argument("--check",action="store_true")
    args=p.parse_args()
    rows=compute()
    path=HERE/"independent_results.json"
    if args.write:
        with path.open("x",encoding="utf-8") as fp:
            json.dump(rows,fp,indent=2,allow_nan=False)
            fp.write("\n")
    else:
        compare(rows,json.loads(path.read_text(encoding="utf-8")))
        print("3002 independent: retained writer, signed spectator/directivity, joint pointer and two material ports passed")
