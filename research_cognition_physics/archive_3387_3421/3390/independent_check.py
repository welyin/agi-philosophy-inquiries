"""Cycle-cover Fourier polynomials, finite Haar integration and the reflection test."""
import argparse
import itertools
import json
import math
import os
from fractions import Fraction
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np


HERE=Path(__file__).resolve().parent
K=Fraction(31,250)
CHORDS=[(2,3),(4,5),(4,6),(5,7),(6,7)]
ZERO=(0,0,0,0,0)
PLOOP=np.array([0,1,-1,1,-1])
QLOOP=np.array([-1,0,0,0,0])
COUNTS=[1,2,128,1024,4096]


def covers(rows,cols,cofactor_sign=1):
    total={}
    for perm in itertools.permutations(cols):
        hop=0
        power=[0]*5
        for i,j in zip(rows,perm):
            if i==j:
                continue
            if (i^j) not in (1,2,4):
                break
            edge=tuple(sorted((i,j)))
            if edge in CHORDS:
                power[CHORDS.index(edge)]+=1 if i<j else -1
            hop+=1
        else:
            parity=sum(perm[i]>perm[j] for j in range(len(perm)) for i in range(j))
            m=tuple(power)
            total[m]=total.get(m,0)+cofactor_sign*(-1)**parity*(-K)**hop
    return {m:a for m,a in total.items() if a}


def exact_inverse(mat):
    size=len(mat)
    eye=[[Fraction(i==j) for j in range(size)] for i in range(size)]
    table=[list(row)+extra for row,extra in zip(mat,eye)]
    for j in range(size):
        pivot=next(i for i in range(j,size) if table[i][j])
        table[j],table[pivot]=table[pivot],table[j]
        x=table[j][j]
        table[j]=[a/x for a in table[j]]
        for i in range(size):
            if i!=j:
                x=table[i][j]
                table[i]=[a-x*b for a,b in zip(table[i],table[j])]
    return [row[size:] for row in table]


def limit(det,cof):
    dflat=sum(det.values())
    g=sum(cof.values())/dflat
    assert g==6*K**3/((1-K*K)*(1-9*K*K))
    h=[[-sum(c*m[i]*m[j] for m,c in det.items())/dflat for j in range(5)] for i in range(5)]
    inv=exact_inverse(h)
    def bilinear(p,q):
        return sum(int(p[i])*inv[i][j]*int(q[j]) for i in range(5) for j in range(5))
    pp=bilinear(PLOOP,PLOOP)
    pq=bilinear(PLOOP,QLOOP)
    return dict(variance=float(pp),parallel=float(pq),matter_flat=float(g),
                reflection_mixed_first=float(-g*pq/2),reflection_mixed_second=float(g*pq/2),
                parallel_rational=str(pq),mixed_first_rational=str(-g*pq/2))


def tail(r,power,first):
    factor=r*(power+first)/(first+1)
    if factor>=1:
        return None
    return math.comb(power+first-1,first)*r**first/(1-factor)


def contour_bound(n,count,r,edge_r,bnorm):
    # Shift a single angle, compare its analytic continuation to the real d^-N
    # at the same point, then telescope five positive quadrature operators.
    best=None
    for sigma in np.arange(.05,8,.05):
        delta=edge_r*(math.cosh(sigma)-1)
        if delta>=1-r:
            break
        log_eta=math.log(2)-np.log(-np.expm1(-n*sigma))-n*sigma-count*np.log1p(-delta/(1-r))
        if log_eta>=math.log(.9):
            continue
        eta=math.exp(log_eta)
        obs=max(math.exp(2*sigma),bnorm*math.exp(3*sigma)/(1-r-delta))
        val=5*count*(obs+1)*eta*(1+eta)**4/(1-eta)**5
        best=val if best is None else min(best,val)
    return best


def integrate(n,det,cof):
    coeff0=float(det[ZERO])
    r=sum(abs(float(a))/coeff0 for m,a in det.items() if m!=ZERO)
    edge_r=max(sum(abs(float(a))/coeff0 for m,a in det.items() if m[j]) for j in range(5))
    bnorm=sum(abs(float(a))/coeff0 for a in cof.values())
    # Factor characters into first-three / last-two parts for a small block product.
    m=np.array(sorted(set(det)|set(cof)))
    ia=np.array(list(itertools.product(range(n),repeat=3)))
    ib=np.array(list(itertools.product(range(n),repeat=2)))
    unity=np.exp(2j*np.pi*np.arange(n)/n)
    left=unity[ia@m[:,:3].T % n]
    right=unity[m[:,3:]@ib.T % n]
    c=np.array([[float(d.get(tuple(x),0))/coeff0 for x in m] for d in (det,cof)])
    sums=np.zeros((len(COUNTS),5))
    for start in range(0,len(ia),160):
        sl=slice(start,start+160)
        d=((left[sl]*c[0])@right).real
        g=((left[sl]*c[1])@right)/d
        def angle(loop):
            return ((ia[sl]@loop[:3])[:,None]+(ib@loop[3:])[None,:])%n
        sinp=unity[angle(PLOOP)].imag
        sinq=unity[angle(QLOOP)].imag
        # gamma1 is a tree path. gamma2 includes the first chord, 2 -> 3.
        second=g*unity[-ia[sl,0]%n,None]
        obs=np.stack(np.broadcast_arrays(np.ones_like(d),sinp**2,sinp*sinq,sinp*g.imag,sinp*second.imag))
        for i,count in enumerate(COUNTS):
            sums[i]+=obs.reshape(5,-1)@(d**(-count)).ravel()
    data={}
    for count,row in zip(COUNTS,sums):
        vals=count*row[1:]/row[0]
        bound=tail(r,count+1,n-3)
        assert abs(vals[2]+vals[3])<3e-9
        data[str(count)]=dict(scaled_P_variance=vals[0],scaled_PQ=vals[1],
                              scaled_mixed_first=vals[2],scaled_mixed_second=vals[3],
                              scaled_contour_alias_bound=contour_bound(n,count,r,edge_r,bnorm),
                              conservative_scaled_alias_bound=None if bound is None else
                              4*count*(1+bnorm)*bound)
    return data


def compute():
    det=covers(list(range(8)),list(range(8)))
    cof=covers(list(range(7)),list(range(1,8)),-1)
    sparse_norm=sum(abs(float(a/det[ZERO])) for m,a in det.items() if m!=ZERO)
    finite={str(n):integrate(n,det,cof) for n in [12,18,24]}
    target=limit(det,cof)
    for count in COUNTS:
        small,big=(finite[str(n)][str(count)] for n in [12,18])
        if count in [1,2,128]:
            assert abs(small["scaled_PQ"]-big["scaled_PQ"])<4e-11
    return dict(kappa=float(K),determinant_characters=len(det),green_numerator_characters=len(cof),
                nonconstant_relative_Fourier_norm=sparse_norm,exact_scaled_limits=target,
                finite_Haar_product_grids=finite)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,(str,type(None))):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=3e-7,abs_tol=3e-10),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=compute()
    path=HERE/"independent_results.json"
    if args.check:
        compare(json.loads(path.read_text(encoding="utf8")),result)
        print("3390 independent OK")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
