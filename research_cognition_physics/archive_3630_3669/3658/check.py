"""Conserved algebraic vector vertices, physical signed preparations and static residues."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I, X, Y, Z = np.eye(4)
METRIC = np.diag([-1., 1., 1., 1.])


def sym(a,b):
    return np.outer(a,b)+np.outer(b,a)


def gr(a,b):
    return 2*np.sum((METRIC@a@METRIC)*b)-np.trace(METRIC@a)*np.trace(METRIC@b)


def forms(t):
    return np.array([t[0,0],t[0,1],t[0,2],t[0,3],t[1,1],t[2,2],t[3,3],t[1,2],t[1,3],t[2,3]])


def maxwell(a,b,W):
    return np.trace(METRIC@a@W@b.T)


def kernel(a,b,W,C):
    return maxwell(a,b,W)+(C@forms(a))@(C@forms(b))


def signed_beams(v, axis, channel):
    if channel=="j":
        return [(s/(2*v),I+s*v*axis) for s in (-1,1)]
    d1,d2=axis
    return [(s/(2*math.sqrt(2)*v*v), I+t*v*(d1+s*d2)/math.sqrt(2))
            for s,t in itertools.product((-1,1),repeat=2)]


def rotated_bases():
    for axes in itertools.permutations((X,Y,Z)):
        for signs in itertools.product((-1,1),repeat=3):
            triad=np.array([s*a for s,a in zip(signs,axes)])
            if np.linalg.det(triad[:,1:])>0:
                yield triad


def modular_rank(a,p):
    a=np.array(a,dtype=np.int64)%p
    rank=0
    for j in range(a.shape[1]):
        pivot=np.flatnonzero(a[rank:,j])
        if not len(pivot):
            continue
        i=rank+int(pivot[0])
        a[[rank,i]]=a[[i,rank]]
        a[rank]=(a[rank]*pow(int(a[rank,j]),-1,p))%p
        a[rank+1:]=(a[rank+1:]-np.outer(a[rank+1:,j],a[rank]))%p
        rank+=1
    return rank


def finite_ward(cfg):
    cols=list(itertools.combinations_with_replacement(range(4),2))
    components=cfg["spatial_components"]
    rows=[]
    for spatial in itertools.product(components,repeat=3):
        v=(cfg["time_component"],*spatial)
        assert v[0]**2>sum(x*x for x in spatial)
        vv=np.array([v[i]*v[j] for i,j in cols])
        for i in (1,2,3):
            eq=np.zeros((4,10),dtype=int)
            eq[0]=-v[i]*vv
            eq[i]=v[0]*vv
            rows.append(eq.ravel())
    rank=modular_rank(rows,cfg["prime"])
    assert rank==36
    return dict(timelike_directions=len(rows)//3,equations=len(rows),coefficients=40,
                rank_mod_prime=rank,nullity_over_reals=4)


def all_rotations(W,C,v):
    rows=[]
    Wavg=np.zeros((4,4))
    for x,y,z in rotated_bases():
        rotation=np.array([I,x,y,z])
        Wavg+=rotation@W@rotation.T/24
        channels=[sym(I,x),sym(I,y),sym(x,y)/math.sqrt(2)]
        preps=[signed_beams(v,x,"j"),signed_beams(v,y,"j"),signed_beams(v,(x,y),"s")]
        direct=[]
        for t,prep in zip(channels,preps):
            np.testing.assert_allclose(t@z,0,atol=1e-13)
            beams=[(a,np.outer(b,b)) for a,b in prep]
            np.testing.assert_allclose(sum(a*b for a,b in beams),t,atol=5e-15)
            block=sum(a*b*kernel(l,r,W,C) for a,l in beams for b,r in beams)
            direct.append(kernel(t,t,W,C))
            np.testing.assert_allclose(block,direct[-1],atol=7e-14)
        Kx,Ky,Ks=direct
        cert=(Kx+Ky)/2+Ks
        scalar=sum(weight*np.linalg.norm(C@forms(t))**2 for weight,t in zip([.5,.5,1],channels))
        np.testing.assert_allclose(cert,W[0,0]+scalar,atol=5e-14)
        np.testing.assert_allclose([gr(t,t) for t in channels],[-4,-4,2],atol=1e-13)
        worst=max(abs(Kx+4)/4,abs(Ky+4)/4,abs(Ks-2)/2)
        assert worst>=1/3-2e-14
        rows.append([Kx,Ky,Ks,cert,worst])
    ws=np.trace(W[1:,1:])/3
    np.testing.assert_allclose(Wavg,np.diag([W[0,0],ws,ws,ws]),atol=1e-14)
    vals=np.array(rows)
    return dict(rotations=len(rows),W00=W[0,0],ws=ws,
                range_of_fixed_direction_certificate=[vals[:,3].min(),vals[:,3].max()],
                range_of_worst_relative_errors=[vals[:,4].min(),vals[:,4].max()],
                first_fixed_orientation=rows[0])


def extra_tests(W,C):
    d=np.outer(I,I)
    right=np.outer(I+X,I+X)
    left=np.outer(I-X,I-X)
    probes=[(d,d),(d,right),(d,left),(right,right),(left,left),(right,left)]
    return dict(channels=["dust_dust","dust_plus","dust_minus","plus_plus","minus_minus","plus_minus"],
                model=[kernel(a,b,W,C) for a,b in probes],target=[gr(a,b) for a,b in probes])


def finite_window(v,p):
    q=2*math.pi/p["cell_length"]
    q_bias=20*p["quartic_remainder_bound"]*q**4/3
    d=p["statistic_interaction_error"]
    e=p["end_load_error_per_reconstructed_channel"]
    errors=[5/3*d*k*k+q_bias+e for k in (1/v,math.sqrt(2)/v**2)]
    return dict(q=q,extrapolation_absolute_bias_bound=q_bias,
                transfer_error_j=errors[0],transfer_error_S=errors[1],
                worst_relative_error_floor_after_allowances=(2-sum(errors))/6,
                null_self_lower_for_two_imperfect_calibrations=
                    (2-p["dust_light_absolute_error"])**2/(1+p["dust_self_absolute_error"]))


def compute(cfg):
    B=np.array(cfg["vector_source_rows"])
    K=np.array(cfg["kinetic_mixing"])
    C=np.array(cfg["scalar_form_rows_rho_jx_jy_jz_xx_yy_zz_xy_xz_yz"])
    W=B.T@np.linalg.solve(K,B)
    L=np.linalg.cholesky(K)
    whitened=np.linalg.solve(L,B)
    np.testing.assert_allclose(whitened.T@whitened,W,atol=5e-15)
    tight=np.diag([0]+[cfg["tight_spatial_weight"]]*3)
    scalar=np.array([[1,0,0,0,1,1,1,0,0,0.]])
    v=cfg["positive_speed"]
    return dict(ward=finite_ward(cfg["finite_ward"]),anisotropic=all_rotations(W,C,v),
                tight=all_rotations(tight,scalar,v),extra=extra_tests(tight,scalar),
                window=finite_window(v,cfg["fixture_contract"]))


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return math.isclose(a,b,abs_tol=3e-13,rel_tol=3e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    out=HERE/"results.json"
    if args.check:
        assert same(data,json.loads(out.read_text(encoding="utf-8")))
        print("3658 OK")
    else:
        out.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
