"""Three-site finite sources; full Fock density and rotated number probes."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
F_SLOPE=1.9426380596304815
BITS=list(itertools.product([0,1],repeat=3))


def annih(i):
    m=np.zeros((8,8),complex)
    for j,b in enumerate(BITS):
        if b[i]:
            v=list(b);v[i]=0
            m[BITS.index(tuple(v)),j]=(-1)**sum(b[:i])
    return m


def density(C):
    # C_ij=<c_i† c_j>, so single-particle wavefunctions diagonalize C.T.
    f,V=np.linalg.eigh(C.T)
    assert min(f)>0 and max(f)<1
    r=np.zeros((8,8),complex)
    for bs in BITS:
        occupied=np.nonzero(bs)[0]
        ket=np.zeros(8,complex)
        for i,bt in enumerate(BITS):
            sites=np.nonzero(bt)[0]
            if len(sites)==len(occupied):
                ket[i]=np.linalg.det(V[np.ix_(sites,occupied)]) if len(occupied) else 1
        mass=np.prod(np.where(bs,f,1-f))
        r+=mass*np.outer(ket,ket.conj())
    return r


def entropy(r):
    e=np.linalg.eigvalsh(r)
    return float(-sum(i*math.log(i) for i in e if i>1e-15))


def run(size):
    k=2*math.pi*(np.arange(size)+.5)/size
    e=-.2*np.cos(k); v=.2*np.sin(k)
    f=1/(1+np.exp(e/np.where(v>0,.12,.04)))
    c=np.array([annih(i) for i in range(3)])
    ns=c.conj().transpose(0,2,1)@c
    op=[]
    for phase in [-math.pi/2,0,math.pi/2,math.pi/3]:
        b=(c[1]+np.exp(1j*phase)*c[2])/math.sqrt(2)
        op.append((2*ns[0]-np.eye(8))@(2*b.conj().T@b-np.eye(8)))
    cc=np.arange(3)[None,:]-np.arange(3)[:,None]
    kmat=np.exp(1j*k[:,None,None]*cc)
    rows={}
    reduced=[]
    for tag in ["original_Gibbs_modes","old_record","new_competitor"]:
        g=[np.zeros(size) for _ in [0,1]]
        for j,sel in enumerate([v>0,v<0]):
            w=f[sel]*(1-f[sel]); cos=np.cos(k[sel])
            if tag=="old_record": g[j][sel]=w*cos
            elif tag=="new_competitor":
                A=np.sum(w*cos**2)/np.sum(w*abs(cos))
                g[j][sel]=A*w*np.sign(cos)
        rho=0; ener=0; num=0
        for a,b in itertools.product([-1,1],repeat=2):
            n=f+a*g[0]+b*g[1]
            assert np.all((n>=0)&(n<=1))
            C=np.mean(n[:,None,None]*kmat,axis=0)
            rho+=density(C)/4
            ener+=np.mean(e*v*n)/4
            num+=np.mean(n)/4
        tr=lambda O: float(np.trace(rho@O).real)
        r01=np.trace(rho.reshape(2,2,2,2,2,2),axis1=2,axis2=5).reshape(4,4)
        reduced.append(r01)
        parity=(2*ns[0]-np.eye(8))@(2*ns[1]-np.eye(8))@(2*ns[2]-np.eye(8))
        rows[tag]={"heat":ener,"filling":num,"double01":tr(ns[0]@ns[1]),
                   "F_minus_i":-F_SLOPE*tr(op[0]),"F_0":-F_SLOPE*tr(op[1]),
                   "F_plus_i":-F_SLOPE*tr(op[2]),"F_pi_over_3":-F_SLOPE*tr(op[3]),
                   "three_occupancy_parity":tr(parity),"S3":entropy(rho),
                   "S2":entropy(r01),"purity3":float(np.trace(rho@rho).real)}
    np.testing.assert_allclose(reduced[1],reduced[2],atol=2e-14)
    for data in rows.values(): assert abs(data["three_occupancy_parity"])<2e-13
    return rows


def calculate():
    finite=run(256); approx=run(32768)
    gap=finite["old_record"]["F_minus_i"]-finite["new_competitor"]["F_minus_i"]
    assert abs(gap)>.001
    return {"finite_256":finite,"dense_32768":approx,"old_minus_new_minus_i_gap":gap,
            "finite_difference_from_dense_max_force":max(abs(t[k]-approx[n][k]) for n,t in finite.items()
                for k in ["F_minus_i","F_plus_i","F_pi_over_3"])}


def check(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: check(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=2e-11,atol=3e-12)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true")
    args=ap.parse_args();path=HERE/"independent_results.json";r=calculate()
    if args.check:
        check(r,json.loads(path.read_text(encoding="utf8")));print("2972 finite source and three-site Fock port verified")
    else:path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
