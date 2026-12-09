"""Exact charge-preserving remote-quadrature readout with one finite partner."""
import json
import math
import sys
from pathlib import Path

import numpy as np


N, W, R, INERTIA = 32, 2, .55, 2.4
DELTA = 2*math.pi*W/N
X = np.array([[0.,1.],[1.,0.]])
AX = np.diag([1.,-1.])  # s=+1, order n=0,1.
LEVELS = [0,1]


def frame(j):
    return np.diag(np.exp(1j*DELTA*j*np.array([.5,-.5])))


def prepare(ell,tracked):
    H=np.zeros((2*N,2*N),complex)
    for j in range(N):
        k=(j+1)%N
        here,there=slice(2*j,2*j+2),slice(2*k,2*k+2)
        U,V=frame(j),frame(k)
        H[here,here]=R*U@X@U.conj().T+np.diag((ell-np.arange(2))**2/(2*INERTIA))
        bond=U@AX@V.conj().T if tracked else AX
        H[here,there]=bond/(2j)
        H[there,here]=H[here,there].conj().T
    E,V=np.linalg.eigh(H)
    return E,V


def amplitudes(spectrum,t):
    E,V=spectrum
    return (V@(np.exp(-1j*E*t)*V[0].conj())).reshape(N,2)


def at_receiver(a,b,j,phase=0.):
    # branch a: ell=0, partner=1; branch b: ell=1, partner=0. Unit overlap
    # survives only for a(n=0) and b(n=1), which share the same shaft momentum 0.
    joint=np.zeros((2,2,3),complex)  # cargo n, partner r, shaft p=-1,0,1
    for n in range(2):
        joint[n,1,1-n]=a[j,n]/math.sqrt(2)
        joint[n,0,2-n]=np.exp(1j*phase)*b[j,n]/math.sqrt(2)
    matrix=joint.reshape(4,3)
    rho=matrix@matrix.conj().T
    contrast=2*rho[2,1]   # |n=1,r=0> versus |n=0,r=1>, fixed lab axis
    np.testing.assert_allclose(contrast,np.exp(1j*phase)*a[j,0].conj()*b[j,1],atol=2e-15)
    symmetric= (rho[1,1]+rho[2,2]).real
    prob=float(np.trace(rho).real)
    # Physical outcomes ±1 and 0. Incoherent source has the same traces/diagonal.
    mixed=rho.copy()
    mixed[1,2]=mixed[2,1]=0.
    assert np.max(abs(np.trace(rho.reshape(2,2,2,2),axis1=1,axis2=3)-
                      np.trace(mixed.reshape(2,2,2,2),axis1=1,axis2=3)))<1e-14
    diff=np.linalg.eigvalsh(rho-mixed)
    distance=.5*np.sum(abs(diff))
    assert abs(distance-abs(contrast)/2)<1e-14
    return {"site_probability":prob,"unconditional_X":float(contrast.real),"unconditional_Y":float(contrast.imag),
            "conditional_X":float(contrast.real/prob),"conditional_Y":float(contrast.imag/prob),
            "calibrated_best_conditional_distance":float(distance/prob),
            "site_and_exchange_active":float(symmetric)}


def compute():
    rows=[]
    for tracked in [False,True]:
        es=[prepare(l,tracked) for l in LEVELS]
        for t in [2.,6.,8.]:
            a,b=[amplitudes(e,t) for e in es]
            for psi in [a,b]:
                assert abs(np.linalg.norm(psi)-1)<1e-13
            records={str(j):at_receiver(a,b,j) for j in [0,2,3,4]}
            # A positive partner gap matches the initial shaft kinetic mismatch.
            # The branch with partner 1 acquires exp(-it/(2I)); the fixed
            # laboratory readout phasor therefore rotates by +t/(2I).
            for j in [0,2,3,4]:
                lab=at_receiver(a,b,j,t/(2*INERTIA))
                records[str(j)]["matched_partner_lab_conditional_X"]=lab["conditional_X"]
                records[str(j)]["matched_partner_lab_conditional_Y"]=lab["conditional_Y"]
            f=at_receiver(a,b,3,math.pi/2)
            assert abs(f["unconditional_X"]+records["3"]["unconditional_Y"])<1e-14
            zs=np.arange(2)
            p1=float((np.sum(abs(a[:,1])**2)+np.sum(abs(b[:,1])**2))/2)
            current_kin=float(sum(np.sum(abs(psi)**2*((l-zs)**2)/(2*INERTIA))/2
                                  for l,psi in zip(LEVELS,[a,b])))
            np.testing.assert_allclose(np.linalg.norm(a[:,1]),np.linalg.norm(b[:,1]),atol=3e-14)
            np.testing.assert_allclose(current_kin,1/(4*INERTIA),atol=3e-14)
            rows.append({"tracked_x":tracked,"t":t,"detectors":records,
                         "sample_n_expectation":p1,"sample_shaft_P_expectation":.5-p1,
                         "sample_shaft_kinetic_change":current_kin-1/(4*INERTIA)})
    return {"s":1,"N":N,"w":W,"I":INERTIA,"onsite":R,"coherent_phase":0.,
            "optional_resonantly_matched_partner_gap":1/(2*INERTIA),"samples":rows}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=2e-12,rtol=2e-12))


if __name__=="__main__":
    d=compute()
    out=Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert equal(d,json.loads(out.read_text(encoding="utf-8")))
        print("3620 independent OK: finite angular partner, remote exchange, and recoil")
    else:
        out.write_text(json.dumps(d,indent=2)+"\n",encoding="utf-8")
