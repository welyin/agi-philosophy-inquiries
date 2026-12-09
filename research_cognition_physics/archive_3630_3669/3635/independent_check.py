"""Calibrated two-port leakage bound and an actual fixed-pulse partner experiment."""
import json
import math
import sys
from pathlib import Path

import numpy as np


def factors(n,r=1.,include_tag=False):
    n=np.array(n,dtype=float)
    np.testing.assert_allclose(n@n,1.,atol=1e-14)
    v=np.array([0.,0.,1.])
    p=np.cross(n,v)
    p/=np.linalg.norm(p)
    t=np.cross(n,p)
    hi=(p-1j*t)/math.sqrt(2)
    lo=hi.conj()
    rows=[math.sqrt(1+r)*hi.conj(),n]
    if include_tag:
        rows.append(math.sqrt(1-r)*lo.conj())
    return np.array(rows,dtype=complex)


def product_data(F):
    x=F.conj().T@F
    b=np.imag([x[1,2],x[2,0],x[0,1]])
    return x,b


def fixed_exchange(F):
    # For either clean two-port sector the pulse angles are pi/2 and pi/4.
    # The destination singular vectors are the two measured physical labels.
    U,s,Vh=np.linalg.svd(F,full_matrices=False)
    assert np.allclose(s,[math.sqrt(2),1.])
    coupling=(U*np.array([math.pi/2,math.pi/4]))@Vh
    H=np.block([[np.zeros((3,3)),coupling.conj().T],[coupling,np.zeros((2,2))]])
    E,V=np.linalg.eigh(H)
    total=(V*np.exp(-1j*E))@V.conj().T
    np.testing.assert_allclose(total.conj().T@total,np.eye(5),atol=3e-15)
    np.testing.assert_allclose(total[3:,:3],-1j*F/math.sqrt(2),atol=3e-15)
    return total


def launch(i,j,sign):
    return (np.eye(3)[:,i]+1j*sign*np.eye(3)[:,j])/math.sqrt(2)


def compute():
    epsilon=.02
    r=1-2*epsilon
    x0=np.array([.6,.8,0.])
    b0=r*x0
    b3=math.sqrt(1-r*r)
    bp=b0+np.array([0,0,b3])
    bm=b0-np.array([0,0,b3])
    leak=factors(x0,r,True)
    gram,b=product_data(leak)
    L=leak[2:].conj().T@leak[2:]
    np.testing.assert_allclose(b,b0,atol=3e-15)
    np.testing.assert_allclose(gram.real,np.eye(3),atol=3e-15)
    np.testing.assert_allclose(np.linalg.eigvalsh(gram),[1-r,1,1+r],atol=3e-15)
    np.testing.assert_allclose(np.max(np.linalg.eigvalsh(L.real)),epsilon,atol=3e-15)
    np.testing.assert_allclose(np.max(np.linalg.eigvalsh(L)),2*epsilon,atol=3e-15)
    # Check whitening also for a non-diagonal experimental metric.
    transform=np.array([[1.2,.23,-.1],[.12,.92,.35],[.21,.05,1.05]])
    tilted,b_tilt=product_data(leak@transform)
    G=tilted.real
    n=np.sqrt((b_tilt@G@b_tilt)/np.linalg.det(G))
    np.testing.assert_allclose(n,r,atol=2e-15)
    fp,fm=factors(bp),factors(bm)
    u0,u1=fixed_exchange(fp),fixed_exchange(fm)
    full=np.kron(u0,np.diag([1.,0.]))+np.kron(u1,np.diag([0.,1.]))
    records=[]
    for i,j in [(1,2),(2,0),(0,1)]:
        for sign in [1,-1]:
            in3=launch(i,j,sign)
            in5=np.r_[in3,np.zeros(2)]
            # Diagonal memory mixture, including its actual initial 1/2 weights.
            p=[]
            for tag in range(2):
                end=(full@np.kron(in5,np.eye(2)[tag])).reshape(5,2)
                assert np.max(abs(end[:,1-tag]))<1e-14
                p.append(float(np.linalg.norm(end[3:,tag])**2))
            np.testing.assert_allclose(p,[.5*(1-sign*bp[(j+1)%3]),
                                          .5*(1-sign*bm[(j+1)%3])],atol=2e-14)
            records.append({"i":i+1,"j":j+1,"quadrature":sign,"pure_plus_click":p[0],
                            "pure_minus_click":p[1],"unknown_tag_click":sum(p)/2,
                            "tag0_given_click":p[0]/sum(p),"click_times_tag_Z":(p[0]-p[1])/2})
    gp,_=product_data(fp)
    gm,_=product_data(fm)
    np.testing.assert_allclose((gp+gm)/2,gram,atol=3e-15)
    return {"epsilon_all_real_rates":epsilon,"whitened_radius":r,
            "training_b12":b0[:2].tolist(),"clean_abs_b3":b3,"actual_leaking_b3":float(b[2]),
            "optimal_worst_real_leak":float(np.linalg.eigvalsh(L.real)[-1]),
            "optimal_worst_complex_absolute_leak":float(np.linalg.eigvalsh(L)[-1]),
            "non_diagonal_metric":G.tolist(),"same_invariant_radius":float(n),
            "fixed_pulse_angles":[math.pi/2,math.pi/4],"joint_counts":records}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=2e-12,rtol=2e-12))


if __name__=="__main__":
    data=compute()
    path=Path(__file__).with_name("independent_results.json")
    if "--check" in sys.argv:
        assert equal(data,json.loads(path.read_text(encoding="utf-8")))
        print("3635 independent OK: sharp real leakage, anisotropic whitening, tagged finite-pulse returns")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
