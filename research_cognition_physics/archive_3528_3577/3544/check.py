"""Movable routing of a shared Heisenberg contact. Units hbar=exchange energy=1."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())
SIGMA=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)


def spin(d):
    j=(d-1)/2
    m=np.arange(d)-j
    plus=np.diag(np.sqrt((j-m[:-1])*(j+m[:-1]+1)),k=-1)
    return [(plus+plus.T)/2,(plus-plus.T)/(2j),np.diag(m)]


def data(d):
    # Factor order p, a, b, C. C is the remaining total spin in a selected sector.
    eye=np.eye(8*d)
    J=spin(d)
    active=sum(np.kron(np.kron(s,s),np.eye(2*d)) for s in SIGMA)
    rest=2*sum(np.kron(np.kron(s,np.eye(4)),g) for s,g in zip(SIGMA,J))
    K=active+rest
    G=(eye-sum(np.kron(np.kron(np.eye(2),np.kron(s,s)),np.eye(d)) for s in SIGMA))/4
    values,vec=np.linalg.eigh(K)
    assert np.max(abs(values-np.rint(values)))<1e-10
    S=(vec*np.where(values>=-1e-8,1,-1))@vec.conj().T
    return K,G,S


def unitary(H,t):
    v,U=np.linalg.eigh(H)
    return (U*np.exp(-1j*t*v))@U.conj().T


def trace(X):
    return float(np.trace(X).real)


def check_finite_work_port(S,G,m,w):
    # For fixed v and total E/E_R the complete spin space is carried isometrically
    # by (r, m=v-r, w=E-m^2). Make the actual sparse embeddings and compare.
    dim=len(G)
    eye=np.eye(dim)
    for initial_r in (0,1):
        v=m+initial_r
        E=m*m+w
        momenta=[v,v-1]
        levels=[E-mu*mu for mu in momenta]
        assert all(CFG["battery_levels_inclusive"][0]<=i<=CFG["battery_levels_inclusive"][1] for i in levels)
        proj=[eye-G,G]
        embed=np.vstack(proj)
        lifted=embed@S@embed.conj().T + np.eye(2*dim)-embed@embed.conj().T
        assert np.allclose(lifted.conj().T@lifted,np.eye(2*dim))
        assert np.allclose(lifted@embed,embed@S)
        charge=np.kron(np.diag(momenta),eye)+np.kron(np.eye(2),G)
        assert np.allclose(charge@lifted,lifted@charge)


def run():
    kappa=CFG["rotational_energy_over_exchange"]
    m=CFG["initial_rotor_m"]
    runs=[]
    for d in CFG["rest_spin_dimensions"]:
        K,G,S=data(d)
        eye=np.eye(len(G))
        prep=[]
        for r,P in [(1,G),(0,eye-G)]:
            rho=P/trace(P)
            other=eye-P
            p_flip=trace(other@S@rho@S)
            expected=(.75 if d==1 else (2*d*d-3)/(d*d*(d*d-1)))
            if r==0:
                expected/=3
            assert abs(p_flip-expected)<1e-12
            read=trace((eye+S)@rho)/2
            v=m+r
            kinetic=kappa*(v*v*eye+(1-2*v)*G)
            H=K+kinetic
            times=[]
            for t in CFG["pulse_times_over_hbar_by_exchange"]:
                U=unitary(H,t)
                out=U@rho@U.conj().T
                f=trace(other@out)
                if d==1:
                    split=math.sqrt((2+kappa*(1-2*v))**2+12)
                    want=12*math.sin(t*split/2)**2 / split**2 / (1 if r else 3)
                    assert abs(f-want)<1e-12
                de=trace(kinetic@(out-rho))
                dq=trace(K@(out-rho))
                assert abs(de+dq)<1e-12
                times.append({"time":t,"transition":f,"rotor_energy_gain":de,
                              "exchange_energy_gain":dq,"rotor_m_gain":(2*r-1)*f})
            prep.append({"r":r,"frozen_plus_read":read,"frozen_recoil_probability":p_flip,
                         "battery_mean_gain_in_E_R":-(2*m*(2*r-1)+1)*p_flip,"released":times})
        assert abs(prep[0]["frozen_plus_read"]-prep[1]["frozen_plus_read"])<1e-12
        check_finite_work_port(S,G,m,CFG["battery_input"])
        runs.append({"rest_d":d,"preps":prep})
    return runs


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,rel_tol=2e-8,abs_tol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=run()
    dest=HERE/"results.json"
    if parser.parse_args().check:
        assert close(result,json.loads(dest.read_bytes()))
        print("3544 routed common reflection, finite inertia and paired work verified")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
