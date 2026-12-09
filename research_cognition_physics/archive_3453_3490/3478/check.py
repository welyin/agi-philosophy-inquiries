"""Gauge-fixed color contraction cross-checked against finite physical role references."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def generators():
    out=[]
    for i,j in ((0,1),(0,2),(1,2)):
        x=np.zeros((3,3),complex)
        x[i,j]=1
        out.extend([(x+x.T)/2,(x-x.T)/(2j)])
    return [*out,np.diag([1.,-1,0])/2,np.diag([1.,1.,-2])/(2*math.sqrt(3))]


def color_block():
    eye=np.eye(3)
    identity=np.eye(9)
    charges=[np.kron(t,eye)-np.kron(eye,t.conj()) for t in generators()]
    casimir=sum(g@g for g in charges)
    pair=eye.ravel()/math.sqrt(3)
    direct=np.kron(pair,pair)
    swap=np.eye(81).reshape((3,3,3,3,81)).swapaxes(0,2).reshape(81,81)
    crossed=swap@direct
    octet=(crossed-direct/3)*3/math.sqrt(8)
    basis=np.stack([direct,octet],axis=1)
    for g in charges:
        assert np.linalg.norm((np.kron(g,identity)+np.kron(identity,g))@basis)<1e-12
    electric=np.kron(casimir,identity)
    c=basis.conj().T@electric@basis
    p=basis.conj().T@swap@basis
    assert np.linalg.norm(electric@basis-basis@c)<1e-12
    assert np.linalg.norm(swap@basis-basis@p)<1e-12
    assert np.allclose(c,np.diag([0,3.])) and np.allclose(p@p,np.eye(2))
    return c,p


def evolution(h,t):
    e,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*t*e))@v.conj().T


def calc():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    c,p=color_block()
    electric=cfg["electric_energy_per_casimir"]*c
    exchange=cfg["exchange_energy"]*p
    bare=electric+exchange
    gap=np.ptp(np.linalg.eigvalsh(bare))
    read_time=2*math.pi/gap
    spin=cfg["local_spin"]
    m=np.arange(-spin,spin+1,dtype=float)
    raise_spin=np.diag(np.sqrt(spin*(spin+1)-m[:-1]*(m[:-1]+1)),-1)
    x=(raise_spin+raise_spin.T)/(2*spin)
    eig,vec=np.linalg.eigh(x)
    ide=np.eye(len(m))
    full=np.kron(electric,np.kron(x,ide))+np.kron(exchange,np.kron(ide,x))
    full_prop=evolution(full,read_time)
    rows=[]
    for le,lp in cfg["calibrations"]:
        ie,ip=np.argmin(abs(eig-le)),np.argmin(abs(eig-lp))
        assert abs(eig[ie]-le)<1e-12 and abs(eig[ip]-lp)<1e-12
        embedding=np.kron(np.eye(2),np.kron(vec[:,ie],vec[:,ip])[:,None])
        h=le*electric+lp*exchange
        prop=evolution(h,read_time)
        gate_error=np.linalg.norm(full_prop@embedding-embedding@prop,ord=2)
        assert gate_error<2e-13
        state=prop[:,0]
        de=float(np.vdot(state,electric@state).real-electric[0,0].real)
        dp=float(np.vdot(state,exchange@state).real-exchange[0,0].real)
        assert abs(le*de+lp*dp)<1e-12
        rows.append(dict(electric_reference=le, exchange_reference=lp, gap=float(np.ptp(np.linalg.eigvalsh(h))),
                         octet_probability=float(abs(state[1])**2), bare_electric_change=de,
                         exchange_change=dp, coherent_gate_error=float(gate_error)))
    return dict(C2=c.real.tolist(), swap=p.real.tolist(), read_time=read_time,
                noncommuting_norm=float(np.linalg.norm(c@p-p@c,ord=2)), cases=rows)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(i,j) for i,j in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-11)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    data=calc()
    dest=HERE/"results.json"
    if ap.parse_args().check:
        assert close(data,json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(json.dumps(data))
