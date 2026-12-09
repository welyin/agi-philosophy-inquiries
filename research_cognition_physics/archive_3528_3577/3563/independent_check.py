"""Loading a self-bound triangular network through the peak of its tensile force."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def bond(r):
    s = np.e*r*r*np.exp(-r*r)
    u = 2/r-2*r
    sp = s*u
    spp = s*(u*u-2/r**2-2)
    gap = np.sqrt(1+4*s)
    return (1-gap)/2,-sp/gap,-spp/gap+2*sp*sp/gap**3


def root(fun,lo,hi):
    assert fun(lo)*fun(hi)<0
    for _ in range(65):
        mid=(lo+hi)/2
        if fun(lo)*fun(mid)<=0:
            hi=mid
        else:
            lo=mid
    return (lo+hi)/2


def compute():
    peak=root(lambda r:bond(r)[2],1.05,2.5)
    instability=root(lambda r:3*bond(r)[2]+bond(r)[1]/r,peak,2.5)
    e0 = bond(1)[0]
    # Independently diagonalize the Bloch Hessian over a reciprocal cell.
    grid=np.linspace(-np.pi,np.pi,93)
    x,y=np.meshgrid(grid,grid)
    w=np.stack([1-np.cos(x),1-np.cos(y),1-np.cos(y-x)],axis=-1).reshape(-1,3)
    w=w[w.sum(axis=1)>1e-10]
    w/=w.sum(axis=1,keepdims=True)
    dirs=np.array([[1,0],[.5,np.sqrt(3)/2],[-.5,np.sqrt(3)/2]])
    dyads=np.einsum("ij,ik->ijk",dirs,dirs)
    weighted=np.einsum("ni,ijk->njk",w,dyads)
    largest=np.max(np.linalg.eigvalsh(weighted))
    assert abs(largest-.75)<1e-12
    values={}
    for r in (1.1,peak,(peak+instability)/2,instability,instability+.01):
        energy,f,kl=bond(r)
        kt=f/r
        eigen=np.linalg.eigvalsh((kl-kt)*weighted+kt*np.eye(2))
        values[f"{r:.8f}"]={"force":f,"radial_tangent":kl,"transverse_tangent":kt,
                             "minimum_normalized_bloch_stiffness":float(eigen.min()),
                             "recoverable_quasistatic_work_per_bond":energy-e0}
    return {"bond_binding":-e0,"force_peak_stretch":peak,"peak_force":bond(peak)[1],
            "fixed_cell_instability_stretch":instability,"maximum_direction_weight":largest,
            "holds":values}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    val=compute()
    tgt=HERE/"independent_results.json"
    def verify(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for k in a:
                verify(a[k],b[k])
        else:
            np.testing.assert_allclose(a,b,rtol=1e-10,atol=3e-13)
    if p.parse_args().check:
        verify(val,json.loads(tgt.read_bytes()))
    else:
        tgt.write_text(json.dumps(val,indent=2)+"\n",encoding="utf8")
