"""Local two-packet swap in SU(3) Gauss sectors; finite-shell counting."""

import argparse
from fractions import Fraction as F
from hashlib import sha256
import json
from math import comb, sqrt
from pathlib import Path

import numpy as np


def generators():
    basis = []
    for i,j in ((0,1),(0,2),(1,2)):
        for v in (1,-1j):
            m = np.zeros((3,3),complex)
            m[i,j],m[j,i]=v/2,np.conj(v)/2
            basis.append(m)
    basis.extend((np.diag([1,-1,0])/2,np.diag([1,1,-2])/(2*sqrt(3))))
    t=np.array(basis)
    triple=np.einsum("aij,bjk,cki->abc",t,t,t)
    f=np.real(-2j*(triple-triple.swapaxes(0,1)))
    d=np.real(2*(triple+triple.swapaxes(0,1)))
    assert np.allclose(np.einsum("abc,dbc->ad",f,f),3*np.eye(8))
    assert np.allclose(np.einsum("abc,dbc->ad",d,d),(5/3)*np.eye(8))
    return f,d


def local_states(edge, amount, f, d):
    # Each packet is vac, occupied local singlet, or one of 8 occupied octets.
    k=1 if edge==0 else 8
    states=[]
    def vec():
        return np.zeros((10,10,k))
    if edge==0 and amount==0:
        a=vec()
        a[0,0,0]=1
        states.append(a)
    if edge==0 and amount==1:
        for i,j in ((0,1),(1,0)):
            a=vec()
            a[i,j,0]=1
            states.append(a)
    if edge==0 and amount==2:
        a,b=vec(),vec()
        a[1,1,0]=1
        b[2:,2:,0]=np.eye(8)/sqrt(8)
        states.extend((a,b))
    if edge==8 and amount in (1,2):
        index=amount-1
        a=vec()
        a[2:,index,:]=np.eye(8)/sqrt(8)
        states.extend((a,a.swapaxes(0,1)))
    if edge==8 and amount==2:
        for tensor in (d,f):
            a=vec()
            a[2:,2:,:]=tensor/np.linalg.norm(tensor)
            states.append(a)
    return states


def sectors():
    f,d=generators()
    dims={}
    signs={}
    for edge in (0,8):
        for j in (0,1,2):
            states=local_states(edge,j,f,d)
            k=len(states)
            dims[edge,j]=k
            if not k:
                signs[edge,j]=0
                continue
            vv=np.vstack([b.ravel() for b in states])
            assert np.allclose(vv@vv.T,np.eye(k))
            for b in states:
                for gen in f:
                    g=np.zeros((10,10))
                    g[2:,2:]=gen
                    et=gen if edge else np.zeros((1,1))
                    delta=(np.einsum("ij,jkl->ikl",g,b)+np.einsum("ij,kjl->kil",g,b)
                           +np.einsum("ij,klj->kli",et,b))
                    assert np.max(np.abs(delta))<1e-12
            swap=np.vstack([b.swapaxes(0,1).ravel() for b in states])@vv.T
            assert np.allclose(swap@swap,np.eye(k))
            signs[edge,j]=int(round(float(np.trace(swap))))
    return dims,signs


def weight(j):
    return F(comb(16,6-j),comb(16,6)) if 0<=j<=6 else F(0)


def totals(dims, signs, deg):
    totals_by_edge={}
    for edge, channels in ((0,{0:1}),(8,deg)):
        nums=[F(0),F(0)]
        a_values=(0,1) if edge==0 else (1,)
        for m,count in channels.items():
            for a in a_values:
                for j in (0,1,2):
                    w=count*weight(m+a+j)
                    nums[0]+=w*dims[edge,j]
                    nums[1]+=w*signs[edge,j]
        totals_by_edge[edge]=nums
    u,s=totals_by_edge[0]
    v,s8=totals_by_edge[8]
    assert s8==0 and s==1+weight(1)+2*weight(2)+2*weight(3)
    assert v==sum(count*(2*weight(m+2)+4*weight(m+3)) for m,count in deg.items())
    p=(u+v-s)/(2*(u+v))
    # Keep all shell, flux and energy counts, bias only swap multiplicity by (1+xi S).
    xi=F(1,2)
    return {"six_U0_U8":list(map(str,(u,v))),"P8":str(v/(u+v)),
            "swap_odd_all":str(p),"swap_odd_if_8":"1/2",
            "altered_odd_all":str(p-xi*v/(2*(u+v))),"altered_odd_if_8":"1/4",
            "P_8_and_swap_odd":str(v/(2*(u+v)))}


def solve():
    dims,signs=sectors()
    return {"B_dimension_by_R_and_j":{str(e):[dims[e,j] for j in (0,1,2)] for e in (0,8)},
            "B_swap_trace_by_R_and_j":{str(e):[signs[e,j] for j in (0,1,2)] for e in (0,8)},
            "m1_one_copy":totals(dims,signs,{1:1}),
            "m0_one_and_m2_two_copies":totals(dims,signs,{0:1,2:2})}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    data=(json.dumps(solve(),ensure_ascii=False,indent=2)+"\n").encode()
    out=Path(__file__).with_name("independent_results.json")
    if args.check or out.exists():
        if out.read_bytes()!=data:
            raise SystemExit("2418 independent results differ")
    else:
        with out.open("xb") as f:
            f.write(data)
    print("2418 independent",sha256(data).hexdigest()[:12])
