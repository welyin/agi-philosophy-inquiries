"""Whole SU(3) color fibers, differential Gauss/Casimir tests and a delayed pointer."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np

HERE=Path(__file__).resolve().parent
I=np.eye(3)
EPS,T=.4,.6


def generators():
    ts=[]
    for i,j in ((0,1),(0,2),(1,2)):
        m=np.zeros((3,3),complex)
        m[i,j]=.5
        ts.append(m+m.conj().T)
        ts.append(-1j*(m-m.conj().T))
    ts.extend((np.diag([1.,-1.,0])/2,np.diag([1.,1.,-2.])/(2*math.sqrt(3))))
    return ts


def random_su(rng):
    a=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
    q,r=np.linalg.qr(a)
    q=q*(np.diag(r)/abs(np.diag(r)))
    q[:,0]/=np.linalg.det(q)
    return q


def crossed(u):
    return np.einsum("il,kj->ijkl",u,u.conj().T).ravel()/3


def build_gate(u):
    # Columns labelled (old left quark, left antiquark, old right quark, right antiquark).
    return np.einsum("ic,js,ak,lt->ijkl asct",u,I,u.conj(),I).reshape(81,81)


def full_check():
    rng=np.random.default_rng(73478)
    ts=generators()
    cl=np.zeros((9,9),complex)
    for t in ts:
        g=np.kron(t,I)-np.kron(I,t.conj())
        cl+=g@g
    cas=np.kron(cl,np.eye(9))
    cas_r=np.kron(np.eye(9),cl)
    d=np.einsum("ij,kl->ijkl",I,I).ravel()/3
    resid=np.zeros(4)
    maxdiff=0.
    for _ in range(4):
        u,gl,gr=[random_su(rng) for _ in range(3)]
        x=crossed(u)
        gate=build_gate(u)
        basis=np.column_stack((d,(3*x-d)/math.sqrt(8)))
        gauge=np.kron(np.kron(gl,gl.conj()),np.kron(gr,gr.conj()))
        resid[0]=max(resid[0],np.max(abs(crossed(gl@u@gr.conj().T)-gauge@x)))
        assert np.max(abs(gate@d-x))<1e-12 and np.max(abs(gate@gate-np.eye(81)))<1e-12
        assert np.max(abs(basis.conj().T@basis-np.eye(2)))<1e-12
        assert np.max(abs((cas-cas_r)@basis))<1e-12
        for j,step in enumerate((.02,.01,.005)):
            lap=np.zeros(81,complex)
            for t in ts:
                vals,vec=np.linalg.eigh(t)
                move=(vec*np.exp(1j*step*vals))@vec.conj().T
                lap-=(crossed(move@u)+crossed(move.conj().T@u)-2*x)/step**2
            resid[j+1]=max(resid[j+1],np.linalg.norm(lap-cas@x))
        local_s=np.outer(I.ravel(),I.ravel())/3
        for sign in (1,-1):
            psi=basis@np.array([1,sign*1j])/math.sqrt(2)
            reduced=psi.reshape(9,9)@psi.reshape(9,9).conj().T
            assert np.max(abs(reduced-(local_s+(np.eye(9)-local_s)/8)/2))<1e-12
            for e,p in ((1.,1.),(.5,1.),(.5,.5)):
                h=EPS*e*cas+T*p*gate
                gap=math.hypot(T*p*math.sqrt(8)/3,1.5*EPS*e-T*p/3)
                time=math.pi/(4*gap)
                vals,vec=np.linalg.eigh(h)
                state=vec@(np.exp(-1j*time*vals)*(vec.conj().T@psi))
                prob=np.vdot(state,cas@state).real/3
                target=(1-sign*T*p*math.sqrt(8)/(3*gap))/2
                maxdiff=max(maxdiff,abs(prob-target))
    assert resid[0]<1e-12 and resid[3]<resid[2]*.27 and resid[2]<resid[1]*.27
    assert maxdiff<1e-12
    return {"seed":73478,"four_independent_fibers":4,"Gauss_covariance_error":resid[0],
            "Casimir_finite_rotation_steps":[.02,.01,.005],"Casimir_residual_norms":resid[1:].tolist(),
            "max_probability_error_full_color":maxdiff}


def run():
    rows=[]
    for e,p in ((1.,1.),(.5,1.),(.5,.5)):
        v=T*p*math.sqrt(8)/3
        gap=math.hypot(v,1.5*EPS*e-T*p/3)
        probs=[(1-s*v/gap)/2 for s in (1,-1)]
        slope=[-3*s*v for s in (1,-1)]
        pointer=[-2*x*math.sin(3*EPS*.7/2) for x in probs]
        rows.append({"lambda_E":e,"lambda_P":p,"time":math.pi/(4*gap),
                     "p_octet_plus_minus":probs,"initial_Casimir_slopes":slope,
                     "delayed_spin_z_plus_minus":pointer})
    return {"checks":full_check(),"sector_readings":rows,
            "false_direct_mesons_pointer_if_constant_dropped":2*math.sin(1.5*EPS*.7/2)}


def compare(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=4e-9,rel_tol=1e-5)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    output=run()
    file=HERE/"independent_results.json"
    if p.parse_args().check:
        assert compare(output,json.loads(file.read_text(encoding="utf-8")))
        print("3478 independent OK: whole SU(3) color fibers, crossed flux, retarded sign and reference")
    else:
        file.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")
