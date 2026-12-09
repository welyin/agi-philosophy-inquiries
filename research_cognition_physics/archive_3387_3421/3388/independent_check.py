"""Exact finite-graph series and gauge-fixed Haar trapezoids for two tagged faces."""
import argparse
import itertools
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def make_graph(rungs):
    edges=[(4*z+j,4*z+(j+1)%4) for z in range(2) for j in range(4)]
    edges.extend((j,j+4) for j in range(rungs))
    tree=[0,1,2,4,5,6,8]
    chords=[i for i in range(len(edges)) if i not in tree]
    incidence=np.zeros((7,len(edges)),int)
    for i,(a,b) in enumerate(edges):
        if a<7:
            incidence[a,i]=-1
        if b<7:
            incidence[b,i]=1
    tree_flow=np.rint(-np.linalg.solve(incidence[:,tree],incidence[:,chords])).astype(int)
    assert chords[:2]==[3,7]
    return edges,chords,tree_flow


def determinant_terms(edges,chords):
    dim=len(chords)
    hop={}
    for i,(a,b) in enumerate(edges):
        for src,dst,sgn in ((a,b,1),(b,a,-1)):
            v=[0]*dim
            if i in chords:
                v[chords.index(i)]=sgn
            hop[src,dst]=v
    terms=defaultdict(int)
    for p in itertools.permutations(range(8)):
        moves=[(j,k) for j,k in enumerate(p) if k!=j]
        if any(move not in hop for move in moves):
            continue
        m=len(moves)
        inversions=sum(p[i]>p[j] for i in range(8) for j in range(i+1,8))
        v=tuple(sum(hop[step][a] for step in moves) for a in range(dim))
        terms[m,v]+=(-1)**(m+inversions)
    return {key:value for key,value in terms.items() if value}


def expansion(rungs,terms,tree_flow):
    dim=tree_flow.shape[1]
    zeros=(0,)*dim
    nonconstant=[(m,v,c) for (m,v),c in terms.items() if m]
    @lru_cache(maxsize=None)
    def cost(v):
        through_tree=tree_flow@np.asarray(v,int)
        return sum(abs(s) for s in v)+int(np.abs(through_tree).sum())
    @lru_cache(maxsize=None)
    def power(r,m,v):
        if not r:
            return int(not m and v==zeros)
        if m<2*r or m>8*r or m<cost(v):
            return 0
        total=0
        for deg,offset,coeff in nonconstant:
            if deg<=m-2*(r-1):
                total+=coeff*power(r-1,m-deg,tuple(a-b for a,b in zip(v,offset)))
        return total
    def twice_numerator(n,deg):
        opp=(1,-1)+(0,)*(dim-2)
        same=(1,1)+(0,)*(dim-2)
        return sum((-1)**r*math.comb(n+r-1,r)*(power(r,deg,opp)-power(r,deg,same))
                   for r in range(1,deg//2+1))
    data={}
    for n in range(9):
        normalized={}
        for deg in range(2,17,2):
            raw=twice_numerator(n,deg)
            # Measured numerator first turns on at 14. To order 16 divide by
            # the vacuum partition function 1 + N (number of links) kappa^2 + ...
            if deg==16:
                raw-=n*(8+rungs)*twice_numerator(n,14)
            normalized[str(deg)]=raw/2
        factor=n*(n*n-1)/2 if rungs==3 else 0
        assert all(normalized[str(i)]==0 for i in range(2,14,2))
        assert normalized["14"]==factor and normalized["16"]==22*factor
        if n in (1,2,3,8):
            data[str(n)]=normalized
    return data


def quadrature(terms,dim,kappa,n,m):
    coords=np.meshgrid(*([2*np.pi*np.arange(m)/m]*dim),indexing="ij",sparse=True)
    constant=sum(c*kappa**order for (order,v),c in terms.items() if not any(v))
    delta=np.zeros((m,)*dim)
    for (order,v),c in terms.items():
        first=next((x for x in v if x),0)
        if first>0:
            angle=sum(x*t for x,t in zip(v,coords) if x)
            delta+=2*c*kappa**order*np.cos(angle)
    variation=np.expm1(-n*np.log1p(delta/constant))
    # The removed constant integrates either sine and the product to zero exactly.
    observable=np.sin(coords[0])*np.sin(coords[1])
    norm=1+np.mean(variation)
    mean=np.mean(observable*variation)/norm
    variance=np.mean(observable**2*(1+variation))/norm-mean**2
    return float(mean),float(variance)


def run():
    out={}
    for rungs in (2,3):
        edges,chords,f=make_graph(rungs)
        p=determinant_terms(edges,chords)
        series=expansion(rungs,p,f)
        obs={}
        shots={}
        for n,k in ((1,.1),(2,.1),(2,.12),(8,.12)):
            key=f"N{n}_k{k}"
            estimates=[quadrature(p,len(chords),k,n,m) for m in (8,12,16)]
            obs[key]=[v[0] for v in estimates]
            mean,variance=estimates[-1]
            if rungs==3 and n>1:
                shots[key]={"raw_observable_sd":np.sqrt(variance),
                            "independent_draws_for_one_standard_error":variance/mean**2}
        out[f"{rungs}_bridges"]={"orientation":"P and Q both traverse 0,1,2,3 counterclockwise",
              "vertices":8,"links":len(edges),"independent_angles":len(chords),
              "normalized_even_coefficients":series,"Haar_grids_8_12_16":obs,
              "direct_observation":shots}
    for n in ("1","2","3","8"):
        assert max(map(abs,out["2_bridges"]["normalized_even_coefficients"][n].values()))==0
    series=out["3_bridges"]["normalized_even_coefficients"]
    assert max(map(abs,series["1"].values()))==0
    assert series["2"]["14"]>0 and all(series["2"][str(i)]==0 for i in range(2,14,2))
    return out


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return abs(a-b)<1.2e-17+1e-6*abs(b) if isinstance(a,float) else a==b


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=run()
    path=HERE/"independent_results.json"
    if args.check:
        assert compare(out,json.loads(path.read_text(encoding="utf8")))
        print("3388 graph deletion, exact series and Haar grids verified")
    else:
        path.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
