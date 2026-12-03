"""Rational verification at kinetic energies 3/4 and 13/4 and separation two.

Each amplitude is a pair (real, coefficient of i*sqrt(39)).
Only internal channels with the two known local charges enter a collision.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product

import numpy as np


def plus(z,w):
    return (z[0]+w[0],z[1]+w[1])


def times(z,w):
    return (z[0]*w[0]-39*z[1]*w[1],z[0]*w[1]+z[1]*w[0])


def phase(tag, side, site):
    if site==0:
        return (1,0)
    return (F(-7,32),side*(1 if tag==0 else -1)*F(5,32))


def solve(matrix, rhs):
    n=len(matrix)
    aug=[list(row)+[value] for row,value in zip(matrix,rhs)]
    for i in range(n):
        pivot=next(j for j in range(i,n) if aug[j][i])
        aug[i],aug[pivot]=aug[pivot],aug[i]
        norm=aug[i][i]
        aug[i]=[val/norm for val in aug[i]]
        for j in range(n):
            if j!=i and aug[j][i]:
                factor=aug[j][i]
                aug[j]=[x-factor*y for x,y in zip(aug[j],aug[i])]
    return [row[-1] for row in aug]


@lru_cache(None)
def collision(initial,side):
    tag,bits=initial
    counts=tuple(int(tag==i+1)+bits[i] for i in range(2))
    modes=[(t,s) for t in range(3) for s in product(range(2),repeat=2)
           if tuple(int(t==i+1)+s[i] for i in range(2))==counts]
    size=2*len(modes)
    # Contact maps only charge-neutral to the actual tag of that site and conversely.
    edges=[]
    for site in (0,1):
        for idx,(t,s) in enumerate(modes):
            if t==0 and s[site]:
                new=list(s)
                new[site]=0
                a=site*len(modes)+idx
                b=site*len(modes)+modes.index((site+1,tuple(new)))
                edges.extend([(a,b),(b,a)])
    G0=(0,F(-4,39))
    A=[[F(int(i==j)) for j in range(2*size)] for i in range(2*size)]
    for dst,src in edges:
        j,chan=divmod(dst,len(modes))
        for other in (0,1):
            row=other*len(modes)+chan
            coeff=G0 if other==j else times(G0,phase(modes[chan][0],1,1))
            re,im=coeff
            A[row][src]-=re
            A[row][src+size]+=39*im
            A[row+size][src]-=im
            A[row+size][src+size]-=re
    seed=[phase(tag,side,j) if mode==initial else (0,0) for j in (0,1) for mode in modes]
    sol=solve(A,[v[0] for v in seed]+[v[1] for v in seed])
    strengths={}
    for out,mode in enumerate(modes):
        prob=F(0)
        for direction in (1,-1):
            amp=(int(direction==side and mode==initial),0)
            for dst,src in edges:
                j,c=divmod(dst,len(modes))
                if c==out:
                    prop=times(G0,phase(mode[0],-direction,j))
                    amp=plus(amp,times(prop,(sol[src],sol[src+size])))
            prob+=amp[0]**2+39*amp[1]**2
        if prob:
            strengths[mode]=prob
    assert sum(strengths.values())==1
    return strengths


def transition(states):
    L=len(states[0][1])
    M=np.full((len(states),len(states)),F(0),dtype=object)
    for r,(bits,tags) in enumerate(states):
        for owner,tag in enumerate(tags):
            for side in (1,-1):
                for (tagout,bitsout),prob in collision((tag,bits),side).items():
                    tagsout=list(tags)
                    tagsout[owner]=tagout
                    col=states.index((bitsout,tuple(tagsout)))
                    M[r,col]+=prob/(2*L)
    assert (M.T==M).all()
    assert all(sum(row)==1 for row in M)
    return M


def contract_16(P):
    m=P
    for _ in range(4):
        m=m@m
    return max(sum(abs(x-y) for x,y in zip(row,other))/2 for row in m for other in m)
