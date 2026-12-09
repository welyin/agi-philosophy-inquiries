"""Local covariant comparisons, direction records and Bragg spin response on a magnetic stripe."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
I=np.eye(2)
X=np.array([[0,1],[1,0]],complex)
Y=np.array([[0,-1j],[1j,0]])
Z=np.diag([1.,-1.])
PAULI=(X,Y,Z)


def shifts(size, q, amplitude):
    # Translation convention T_x v(x)=v(x+1) has eigenvalue exp(+ik).
    return [np.roll(np.eye(size),1,axis=0).T,np.diag(np.exp(1j*amplitude*np.sin(q*np.arange(size)))),np.eye(size)]


def assemble(links,mass,J,coherent, literal=False):
    n=len(links[0])
    eye=np.eye(n)
    proj=[(t-t.conj().T)/(2j) for t in links]
    cosine_loss=[eye-(t+t.conj().T)/2 for t in links]
    kinetic=sum(np.kron(p,u) for p,u in zip(PAULI,proj))
    if literal:
        W=np.zeros((2*n,2*n),complex)
        for orient in itertools.product((1,-1),repeat=3):
            ds=[np.kron(p, s*((t if s>0 else t.conj().T)-eye)) for p,s,t in zip(PAULI,orient,links)]
            if coherent:
                d=sum(ds)
                W+=d.conj().T@d/8
            else:
                W+=sum(d.conj().T@d for d in ds)/8
        W*=J/2
    elif coherent:
        W=J/2*(kinetic@kinetic+np.kron(I,sum(c@c for c in cosine_loss)))
    else:
        W=J*np.kron(I,sum(cosine_loss))
    return np.kron(X,J*kinetic)+np.kron(Z,mass*np.eye(2*n)+W)


def calc(cfg):
    rows=[]
    n,J=cfg["ring_sites"],cfg["J"]
    site=np.arange(n)
    for mass in cfg["masses"]:
        inertia=mass/(J*(mass+J))
        for mode in cfg["momentum_indices"]:
            p=2*np.pi*mode/n
            q=2*p
            s=np.sin(p)
            M=mass+J*(1-np.cos(p))
            e=np.hypot(J*s,M)
            A=np.sqrt((1+M/e)/2)
            B=J*s/(2*e*A)
            vplus=np.kron([A,0,0,B],np.exp(1j*p*site)/np.sqrt(n))
            vminus=np.kron([A,0,0,-B],np.exp(-1j*p*site)/np.sqrt(n))
            h0=assemble(shifts(n,q,0),mass,J,False)
            E,V=np.linalg.eigh(h0)
            neg=V[:,E<0]
            assert np.linalg.norm(h0@vminus-e*vminus)<1e-12
            for coherent in (False,True):
                phi=cfg["bare_phase_step"]
                delta=(assemble(shifts(n,q,phi),mass,J,coherent)-assemble(shifts(n,q,-phi),mass,J,coherent))/(2*phi)
                slope=float(np.vdot(vplus,delta@vminus).real)
                analytic=J*s*(J+(M if coherent else 0))/(2*e)
                assert abs(slope-analytic)<2e-10
                links=shifts(n,q,cfg["pulse_phase"])
                H=assemble(links,mass,J,coherent)
                assert np.linalg.norm(H-assemble(links,mass,J,coherent,literal=True))<2e-12
                phase=np.diag(np.exp(.31j*np.cos(3*2*np.pi*site/n)))
                new=[phase@t@phase.conj().T for t in links]
                gauge=np.kron(np.eye(4),phase)
                assert np.linalg.norm(assemble(new,mass,J,coherent)-gauge@H@gauge.conj().T)<2e-12
                Ep,Vp=np.linalg.eigh(H)
                U=(Vp*np.exp(-1j*Ep*cfg["pulse_duration"]))@Vp.conj().T
                out=U@vminus
                sea=U@neg
                def mean(h,states):
                    return np.vdot(states,h@states).real
                tag_work=mean(h0,out)-e
                sea_work=mean(h0,sea)-np.sum(E[E<0])
                source=mean(H-h0,vminus)+mean(h0-H,out)
                assert abs(tag_work-source)<2e-12
                assert abs(sea_work-mean(H-h0,neg)-mean(h0-H,sea))<1e-10
                rows.append(dict(mass=mass, mode=mode, encoded="coherent" if coherent else "tagged",
                                 bragg_slope=slope, finite_q_normalized_spin=2*inertia*slope/s,
                                 soft_g_over_2=1. if coherent else J/(J+mass),
                                 same_spin_transfer=float(abs(np.vdot(vplus,out))**2),
                                 weak_two_level_first_lobe=float(np.sin(analytic*cfg["pulse_phase"]*cfg["pulse_duration"])**2),
                                 net_work_added_charge=float(tag_work),net_work_sea_block=float(sea_work)))
    return dict(rows=rows)


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    return np.isclose(a,b,rtol=1e-8,atol=1e-10)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calc(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if args.check:
        assert close(result,json.loads(path.read_bytes()))
    else:
        with path.open("x",encoding="utf8") as handle:
            handle.write(json.dumps(result,indent=2)+"\n")
    print("real covariant differences, finite magnetic stripe, same-spin transition and work passed")
