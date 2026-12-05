"""Charged daughter and countercharge co-transport. Check Bloch and finite Gauss-edge spectra."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


DIRS = ((1,0), (0,1), (1,1), (1,-1))
HOP = .4
FIELD = 1.0


def gaps(binding, background, q=1):
    return np.array([[u + FIELD*((e+s*q)**2-e**2) for s in (1,-1)]
                     for u,e in zip(binding, background)])


def shift_root(k, ds):
    f = np.array([2*HOP**2*(1+math.cos(k[0]*x+k[1]*y)) for x,y in DIRS])
    lo, hi = 0., 1.
    def rhs(value):
        return float(np.sum(f[:,None]/(ds+value)))
    while hi < rhs(hi):
        hi *= 2
    for _ in range(90):
        mid = (lo+hi)/2
        if mid < rhs(mid):
            lo = mid
        else:
            hi = mid
    root=(lo+hi)/2
    residue = 1/(1+float(np.sum(f[:,None]/(ds+root)**2)))
    return root, residue


def bloch(k, ds):
    matrix = np.diag([0.,*ds.flatten()]).astype(complex)
    for j,(x,y) in enumerate(DIRS):
        for s in range(2):
            b = 1+2*j+s
            matrix[0,b] = -HOP*(1+np.exp(1j*(x*k[0]+y*k[1])))
            matrix[b,0] = matrix[0,b].conjugate()
    return matrix


def direct_torus(size, ds):
    # Orbitals: local neutral bound pair, or one of two actual separated configurations per oriented edge.
    def index(x,y,s):
        return 9*((x%size)*size+(y%size))+s
    h=np.zeros((9*size*size,9*size*size))
    for x in range(size):
        for y in range(size):
            for j,(a,b) in enumerate(DIRS):
                for s in range(2):
                    edge=index(x,y,1+2*j+s)
                    h[edge,edge]=ds[j,s]
                    for end in (index(x,y,0),index(x+a,y+b,0)):
                        h[edge,end]=h[end,edge]=-HOP
    return h


def run():
    p=math.pi/2
    ua,ub=(2,2,1,4),(2,2,4,1)
    bg=(0,0,0,0)
    da,db=gaps(ua,bg),gaps(ub,bg)
    r0,weight=shift_root((0.,0.),da)
    axis_differences=[]
    for x in np.linspace(-np.pi,np.pi,77):
        for k in ((x,0),(0,x)):
            axis_differences.append(abs(shift_root(k,da)[0]-shift_root(k,db)[0]))
    assert max(axis_differences)<1e-12
    for bgtest in (bg,(1,0,0,-1)):
        ds=gaps(tuple(u+2 for u in ua),bgtest)
        assert np.all(ds>0)
        for k in ((0,0),(.83,-.22),(p,p),(p,-p)):
            r,z=shift_root(k,ds)
            values,states=np.linalg.eigh(bloch(k,ds))
            assert abs(values[0]+r)<1e-12 and abs(z-abs(states[0,0])**2)<1e-12
            assert abs(shift_root(k,gaps(tuple(u+2 for u in ua),bgtest,-1))[0]-r)<1e-12
    grid = [2*np.pi*j/4 for j in range(4)]
    for ds in (da,db):
        all_bloch=np.sort(np.concatenate([np.linalg.eigvalsh(bloch((x,y),ds)) for x in grid for y in grid]))
        assert np.max(abs(all_bloch-np.linalg.eigvalsh(direct_torus(4,ds))))<1e-12
    ds=np.array(DIRS)
    weights=2*HOP**2*np.sum(1/(da+r0),axis=1)
    tensor=weight * (ds.T @ (weights[:,None]*ds))
    h=.0002
    mixed=(shift_root((h,-h),da)[0]-shift_root((h,h),da)[0])/(2*h*h)
    assert abs(mixed-tensor[0,1])<2e-8

    def observable(d):
        return [round(r0-shift_root(k,d)[0],12) for k in ((p,0),(0,p),(p,p),(p,-p))]
    out_a,out_b=observable(da),observable(db)
    assert out_a[:2]==out_b[:2] and out_a[2:]==out_b[2:][::-1]
    return {
        "round":2589,"status":"finite constructed contact, spectra not experimental data",
        "torus_side":4,"hopping":HOP,"electric_coefficient":FIELD,
        "background_link_e":list(bg),"binding_X_Y_ne_se_model_A":list(ua),
        "binding_X_Y_ne_se_model_B":list(ub),
        "paired_branch_delta_at_zero":round(r0,12),"paired_line_weight_at_zero":round(weight,12),
        "k_order":"(pi/2,0), (0,pi/2), (pi/2,pi/2), (pi/2,-pi/2)",
        "energy_shifts_A":out_a,"energy_shifts_B":out_b,
        "mixed_spatial_hessian_A":round(tensor[0,1],12),
        "mixed_spatial_hessian_B":round(-tensor[0,1],12),
        "diagonal_contrast_A":round(out_a[2]-out_a[3],12),
    }


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data=(json.dumps(run(),indent=2)+"\n").encode()
    out=Path(__file__).with_name("independent_results.json")
    if parser.parse_args().check:
        if out.read_bytes()!=data:
            raise SystemExit("independent 2589 mismatch")
    else:
        out.write_bytes(data)
    print("2589 independent",hashlib.sha256(data).hexdigest()[:12])
