"""Finite periodic curvature images and independent integer obstruction witnesses."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def shift(x,i,j=1):
    return np.roll(x,j,axis=i)


def forward(x,i):
    return shift(x,i)-x


def central(x,i):
    return (shift(x,i)-shift(x,i,-1))/2


def lap(x,i):
    return shift(x,i)+shift(x,i,-1)-2*x


def curvature(h, centred):
    trace=sum(h[:3])
    result=np.zeros_like(trace,dtype=float)
    for i in range(3):
        a=h[i]-trace
        result += central(central(a,i),i) if centred else lap(a,i)
    derivative=central if centred else forward
    for a,(i,j) in zip(h[3:],itertools.combinations(range(3),2),strict=True):
        result+=2*derivative(derivative(a,j),i)
    return result


def run():
    N=4
    shape=(N,)*3
    v=np.zeros(shape)
    v[0,0,0]=1
    n=v.size
    mats=[]
    for centred in (False,True):
        columns=[]
        for component in range(6):
            h=np.zeros((6,*shape))
            h[component]=v
            kernel=curvature(h,centred)
            columns.extend(np.roll(kernel,t,(0,1,2)).ravel() for t in np.ndindex(shape))
        mats.append(np.stack(columns,axis=1))
    ranks=[int(np.linalg.matrix_rank(A)) for A in mats]
    assert ranks==[n-1,n-8]
    coordinates=np.indices(shape)
    alternating=(-1)**coordinates[0]
    check=lap(v,0)
    assert np.sum(alternating*check)==-4
    centered_projection=np.linalg.norm(mats[1]@np.linalg.lstsq(mats[1],check.ravel(),rcond=None)[0]-check.ravel())
    assert centered_projection>0
    one_hop=forward(v,0)
    sol=np.linalg.lstsq(mats[0],one_hop.ravel(),rcond=None)[0]
    assert np.max(abs(mats[0]@sol-one_hop.ravel()))<1e-12
    # These functionals kill all integer columns on a periodic 4x4x4 torus.
    parity_xy=(coordinates[0]*coordinates[1])%2
    parity_pure=np.sum(coordinates*(coordinates-1)//2,axis=0)%2
    for functional in (parity_xy,parity_pure):
        assert np.all((functional.ravel()@mats[0]).astype(int)%2==0)
    mixed=forward(forward(v,0),1)
    assert np.sum(parity_xy*mixed)%2==1 and np.sum(parity_pure*check)%2==1
    shear=np.zeros((6,*shape))
    shear[3]=v/2
    np.testing.assert_array_equal(curvature(shear,False),mixed)
    diag=np.zeros((6,*shape))
    diag[0]=v/2
    diag[1]=diag[2]=-v/2
    np.testing.assert_array_equal(curvature(diag,False),check)
    assert np.all((coordinates[0].ravel()@mats[0]).astype(int)%N==0)
    assert np.sum(coordinates[0]*one_hop)%N==1
    return {"round":3066,"periodic_side":N,"sites":n,
            "rank_forward_staggered":ranks[0],"rank_all_central":ranks[1],
            "central_checkerboard_quadrupole_pairing":-4,
            "all_central_best_l2_error_for_axial_quadrupole":round(float(centered_projection),10),
            "real_global_one_hop_exists_on_torus":True,
            "integer_one_hop_dipole_residue_mod_N":1,
            "integer_mixed_mod2_and_axial_mod2_obstructions":[1,1],
            "half_shear_and_half_diagonal_exact_stencils":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    verify=parser.parse_args().check
    result=run()
    path=HERE/"independent_results.json"
    if verify:
        if result!=json.loads(path.read_text(encoding="utf8")):
            raise SystemExit("3066 verification failed")
        print("3066 periodic and quantization checks passed")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
