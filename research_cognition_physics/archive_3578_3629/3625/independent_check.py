"""Odd displacement source at an alternating handed-bond interface."""
import json
import math
import sys
from pathlib import Path

import numpy as np


M,K,DELTA,V=4.,4.,2.2,.8


def ke(s,w):
    return K-2*V**2/(DELTA+s*w)


def root(function,lo=1.,hi=1.5):
    assert function(lo)<0<function(hi)
    for _ in range(65):
        mid=(lo+hi)/2
        if function(mid)>0: hi=mid
        else: lo=mid
    return (lo+hi)/2


W=root(lambda w:M*w*w-ke(1,w)-ke(-1,w))


def incidence(h):
    # One normalized reflection-odd half. Dirichlet at positions 0 and 2h.
    size=2*h-1
    grad=np.zeros((size+1,size))
    grad[:size]+=np.eye(size)
    grad[1:]-=np.eye(size)
    return grad


def enlarged(grad,s,w):
    eta=(-1.)**np.arange(len(grad))
    size=grad.shape[1]
    return np.block([[K*grad.T@grad-M*w*w*np.eye(size),math.sqrt(2)*V*grad.T],
                     [math.sqrt(2)*V*grad,np.diag(DELTA+s*eta*w)]])


def sample(h,s):
    grad=incidence(h)
    r=-ke(-s,W)/ke(s,W)
    u=np.zeros(2*h-1)
    u[::2]=r**np.arange(h)
    u/=np.linalg.norm(u)
    eta=(-1.)**np.arange(2*h)
    b=-math.sqrt(2)*V*(grad@u)/(DELTA+s*eta*W)
    mode=np.r_[u,b]
    d=enlarged(grad,s,W)
    np.testing.assert_allclose(d@mode,0,atol=3e-13)
    eigen,vec=np.linalg.eigh(d)
    assert np.sum(abs(eigen)<1e-10)==1
    index=np.argmin(abs(eigen))
    np.testing.assert_allclose(abs(vec[:,index]@mode)/np.linalg.norm(mode),1.,atol=5e-13)
    norm=2*M*W-(s*eta)@(b*b)
    derivative=2*M*W-2*V**2/(DELTA+W)**2+2*V**2/(DELTA-W)**2
    np.testing.assert_allclose(norm,derivative,rtol=5e-13)
    residue=u[0]**2/norm
    drive=np.eye(len(mode))[0]
    windows=[]
    for width in [.03,.006,.0003]:
        # Positive imaginary frequency gives an exponential time window.
        response=np.linalg.solve(enlarged(grad,s,W+1j*width),drive)[0]
        windows.append({"width":width,"width_times_imag_chi":float(width*response.imag)})
    return {"total_bonds":4*h,"polarization":s,"decay_ratio":float(r),
            "positive_norm_including_bonds":float(norm),"local_residue":float(residue),
            "remote_last_odd_residue":float(u[-1]**2/norm),"windowed_local":windows}


def compute():
    rows=[sample(h,s) for h in [6,12,24] for s in [1,-1]]
    for i in [0,2,4]:
        np.testing.assert_allclose(rows[i]["local_residue"],rows[i+1]["remote_last_odd_residue"],atol=1e-14)
    ratio=ke(-1,W)/ke(1,W)
    return {"M":M,"K":K,"Delta":DELTA,"v":V,"static_K_both":ke(1,0),
            "lower_branch_gap":[root(lambda w:M*w*w-2*ke(-1,w)),root(lambda w:M*w*w-2*ke(1,w))],
            "interface_frequency":W,"strong":ke(1,W),"weak":ke(-1,W),
            "amplitude_length_in_two_bond_periods":-1/math.log(ratio),"samples":rows}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=3e-12,rtol=3e-12))


if __name__=="__main__":
    out=Path(__file__).with_name("independent_results.json")
    d=compute()
    if "--check" in sys.argv:
        assert equal(d,json.loads(out.read_text(encoding="utf-8")))
        print("3625 independent OK: interface, full matter amplitudes, remote pole and finite windows")
    else:
        out.write_text(json.dumps(d,indent=2)+"\n",encoding="utf-8")
