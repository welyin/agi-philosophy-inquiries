"""Current-free magnetic gradients, a real six-link ring, and a Pauli-blocked receiver."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("old_links",HERE/"../3377/check.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
F,ONS,U,V=old.params(.16)
J=U[:,None,None]*np.eye(2)+1j*np.einsum("la,aij->lij",V,old.SIG)
DELTA=np.array([.13,-.08,.07])
ORIG=np.array([[0,0,0],[-.25,-.25,-.25],[-1,0,0],[-1.25,.75,-.25],[-1,1,0],[-.25,.75,-.25]])@F.T
CENTER=ORIG.mean(axis=0)
NODES,W=np.polynomial.legendre.leggauss(2)


def phases(vertices,linear,quadratic):
    # A_y=B0*x+g*(x^2-z^2)/2+c*(x^3/3-x*z^2), in the physical lab frame.
    # Its curl is divergence-free and curl-free throughout the sample.
    d=np.roll(vertices,-1,axis=0)-vertices
    xz=vertices[:,None,:]-CENTER+((1+NODES)/2)[None,:,None]*d[:,None,:]
    x,z=xz[:,:,0],xz[:,:,2]
    ay=.8*x+linear*(x*x-z*z)/2+quadratic*(x**3/3-x*z*z)
    return d[:,1]*(ay@W)/2


def matrix(edge):
    h=np.diag(np.repeat([ONS[i%2] for i in range(6)],2)).astype(complex)
    for i,j in enumerate([0,1,2,0,1,2]):
        a=slice(2*i,2*i+2)
        next_site=(i+1)%6
        b=slice(2*next_site,2*next_site+2)
        right=J[j] if i%2==0 else J[j].conj().T
        h[b,a]=np.exp(1j*edge[i])*right
        h[a,b]=h[b,a].conj().T
    return h


def observe(h):
    e,u=np.linalg.eigh(h)
    assert e[6]-e[5]>.9
    empty=u[:,6:]
    w=empty.conj().T[:,:2]
    success=(abs(w)**2).sum()/2
    out=[]
    for t in [1.5,3.,5.]:
        # Mixed initial spins, Pauli-blocked local injection. All final spins kept.
        packet=empty@(np.exp(-1j*e[6:]*t)[:,None]*w)
        out.append(float((abs(packet[6:8])**2).sum()/(2*success)))
    return {"six_electron_energy":e[:6].sum(),"addition_success":success,
            "opposite_endpoint_P_at_t_1p5_3_5":out}


def run():
    moved=ORIG.copy()
    moved[1::2]+=DELTA
    centered=moved-DELTA/2
    result=[]
    for name,g,c in [("uniform",0,0),("source_free_gradient",.6,0),("source_free_curvature",0,1.5)]:
        ref=phases(ORIG,g,c)
        h0=matrix(ref)
        rows=[]
        for label,vtx in [("reference",ORIG),("A_fixed",moved),("center_registered",centered)]:
            edge=phases(vtx,g,c)
            h=matrix(edge)
            phi=sum(edge-ref)
            if not c:
                predicted=-g*(DELTA[0]/2 if label=="A_fixed" else 0)
                assert abs(phi-predicted)<1e-13
            if abs(phi)<1e-13:
                gauge=np.kron(np.diag(np.exp(1j*np.r_[0,np.cumsum(edge-ref)[:-1]])),np.eye(2))
                np.testing.assert_allclose(h,gauge@h0@gauge.conj().T,atol=2e-14)
            rows.append({"layout":label,"flux":sum(edge),"flux_minus_reference":phi,**observe(h)})
        result.append({"field":name,"layouts":rows})
    return {"electronic_sites":6,"filled_electrons":6,"equal_lab_shift_B":DELTA.tolist(),
            "signed_area_vector":(np.cross(ORIG,np.roll(ORIG,-1,axis=0)).sum(axis=0)/2).tolist(),
            "original_center":CENTER.tolist(),"fields":result}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):compare(x,y)
    elif isinstance(a,str):assert a==b
    else: assert math.isclose(a,b,rel_tol=3e-9,abs_tol=4e-13),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    r=run()
    dest=HERE/"independent_results.json"
    if args.check:
        compare(r,json.loads(dest.read_text(encoding="utf8")))
        print("3384 physical ring, source-free field variation and occupied-state readout verified")
    else:
        dest.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n",encoding="utf8")
