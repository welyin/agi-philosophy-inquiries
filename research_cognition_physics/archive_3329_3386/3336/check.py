"""Reconstruct a one-loop magnetic source from differences of two physical work readings."""
import argparse
from itertools import combinations, combinations_with_replacement, permutations, product
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def exact_haar(n, order, phases):
    # A projective column: phases of v[1:] and Dirichlet(1,...,1) segment lengths.
    nodes, weights=np.polynomial.legendre.leggauss(order)
    x=(nodes+1)/2
    w=weights/2
    vectors=[]
    probs=[]
    phase_grid=np.asarray(list(product(range(phases),repeat=n-1)))
    angles=np.exp(2j*np.pi*phase_grid/phases)
    for choices in product(range(order),repeat=n-1):
        residual=1.
        prob=1.
        fractions=[]
        for j,i in enumerate(choices):
            beta=n-j-1
            fractions.append(residual*x[i])
            residual *= 1-x[i]
            prob *= w[i]*beta*(1-x[i])**(beta-1)
        fractions.append(residual)
        arr=np.tile(np.sqrt(fractions),(len(angles),1)).astype(complex)
        arr[:,1:]*=angles
        vectors.append(arr)
        probs.extend([prob/len(angles)]*len(angles))
    table=np.concatenate(vectors)
    probs=np.asarray(probs)
    assert abs(probs.sum()-1)<1e-13
    return table,probs


def potential(matrices, r):
    # Each matrix has an optional leading axis for independent work experiments.
    energy=0.
    for i,j in combinations(range(len(matrices)),2):
        x,y=matrices[i],matrices[j]
        comm=x@y-y@x
        energy=energy+np.sum(abs(comm)**2,axis=(-1,-2))/(2*r)
    return energy


def receipts(xs, vectors, cfg):
    n=xs[0].shape[0]
    r=cfg["R"]
    eps=cfg["probe_displacement"]
    template=[np.pad(x,((0,1),(0,1))) for x in xs]
    offset=np.zeros_like(template[0])
    offset[-1,-1]=cfg["local_probe_offset"]
    template.append(offset)
    pairs=list(combinations(range(len(xs)),2))
    signed=[]
    for i,j in pairs:
        works=[]
        for chirality in (1,-1):
            baseline=potential(template,r)
            group=[]
            for start in range(0,len(vectors),256):
                vs=vectors[start:start+256]
                prepared=template.copy()
                for axis,col in [(i,eps*vs),(j,1j*chirality*eps*vs)]:
                    matrix=np.tile(template[axis],(len(vs),1,1))
                    matrix[:,:n,-1]=col
                    matrix[:,-1,:n]=col.conj()
                    prepared[axis]=matrix
                group.extend(potential(prepared,r)-baseline)
            works.append(np.asarray(group))
        signed.append(r*(works[0]-works[1])/(6*eps**2))
    return np.array(signed).T


def sym4(mats,indices):
    val=0j
    for a,b,c,d in permutations(indices):
        val+=np.trace(mats[a]@mats[b]@mats[c]@mats[d])
    return (val/24).real


def one_loop(d,tensor):
    plane={pair:n for n,pair in enumerate(combinations(range(d),2))}
    def val(indices):
        sign=1
        args=[]
        for i,j in indices:
            if i==j:
                return 0.
            sign*=1 if i<j else -1
            args.append(plane[min(i,j),max(i,j)])
        return sign*tensor[tuple(args)]
    out=0.
    for i,j,k,l in product(range(d),repeat=4):
        out+=24*val(((i,j),(j,k),(k,l),(l,i)))
        out-=6*val(((i,j),(i,j),(k,l),(k,l)))
    return float(out)


def analyze(xs,cfg):
    d=len(xs)
    n=xs[0].shape[0]
    vectors,weights=exact_haar(n,*[cfg["quadrature"][key] for key in ("simplex_order","phase_order")])
    readings=receipts(xs,vectors,cfg)
    fs=[1j*(xs[i]@xs[j]-xs[j]@xs[i]) for i,j in combinations(range(d),2)]
    exact=np.stack([np.sum(vectors.conj()*(vectors@f.T),axis=1).real for f in fs],axis=1)
    error=float(np.max(abs(exact-readings)))
    assert error<1e-11
    count=len(fs)
    pair=n*(n+1)*readings.T@(weights[:,None]*readings)
    products=(readings[:,:,None]*readings[:,None,:]).reshape(len(vectors),count**2)
    moment=(products.T@(weights[:,None]*products)).reshape((count,)*4)
    fourth=n*(n+1)*(n+2)*(n+3)*moment
    for axes in ("ab,cd","ac,bd","ad,bc"):
        fourth-=np.einsum(axes+"->abcd",pair,pair)
    fourth/=6
    direct=np.zeros_like(fourth)
    for indices in combinations_with_replacement(range(count),4):
        val=sym4(fs,indices)
        for order in set(permutations(indices)):
            direct[order]=val
    assert np.max(abs(fourth-direct))<1e-10
    measured=one_loop(d,fourth)
    expected=one_loop(d,direct)
    assert np.isclose(measured,expected)
    return {"rank":n,"active_planes":count,"test_columns":len(vectors),
            "source_potential_at_rest":float(potential(xs,cfg["R"])),
            "rms_radius_squared":float(sum(np.trace(x@x).real for x in xs)/n),
            "maximum_work_identity_error":error,
            "Tr_F12_squared_from_work":float(pair[0,0]),
            "mean_signed_work_fourth_in_normalized_units":float(moment[0,0,0,0]),
            "one_loop_W_from_work":measured,"one_loop_W_direct":expected,
            "leading_potential":-5*measured/(128*cfg["far_separation"]**7)}


def calculate(cfg):
    sx=np.array([[0,1],[1,0]],complex)
    sy=np.array([[0,-1j],[1j,0]],complex)
    rows=[]
    for charges in cfg["plane_charges"]:
        xs=[np.kron(np.eye(2),sx),-np.kron(np.diag(charges),sy)/2]
        rows.append(analyze(xs,cfg))
    setting=cfg["mixed_example"]
    n=setting["rank"]
    rng=np.random.default_rng(setting["seed"])
    xs=[]
    for _ in range(setting["spatial_matrices"]):
        a=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        x=(a+a.conj().T)/6
        xs.append(x-np.trace(x)*np.eye(n)/n)
    ratio=rows[1]["one_loop_W_from_work"]/rows[0]["one_loop_W_from_work"]
    assert abs(ratio-25/16)<1e-12
    return {"planar_examples":rows,"blind_far_coefficient_ratio":ratio,
            "mixed_nonspherical_background":analyze(xs,cfg)}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=calculate(json.loads((HERE/"inputs.json").read_bytes()))
    output=HERE/"results.json"
    if parser.parse_args().check:
        assert same(data,json.loads(output.read_bytes()))
    else:
        output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3336 handed work, correlated fourth moments and mixed source contraction verified")
