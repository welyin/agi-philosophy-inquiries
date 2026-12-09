"""Finite local rings and Schwinger references driving a charge-conserving pairing table."""
import argparse
import itertools
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
import numpy as np


HERE=Path(__file__).resolve().parent


def spin(s):
    m=np.arange(-s,s+1.)
    plus=np.diag(np.sqrt(s*(s+1)-m[:-1]*(m[:-1]+1)),k=-1)
    return plus,(plus+plus.T)/2,(plus-plus.T)/(2j),np.diag(m)


def matter():
    n1,n2,b=[(np.arange(8)>>i)&1 for i in range(3)]
    x=np.zeros((8,8))
    for i,j in ((4,3),(2,1),(6,5)):
        x[i,j]=x[j,i]=1
    x[0,0]=x[7,7]=1
    ops=[np.diag(1-2*n1),x,np.diag(1-2*b)]
    charge=np.diag(n1+n2+2*b)
    for op in ops:
        assert np.max(abs(op@op-np.eye(8)))==0 and np.max(abs(op@charge-charge@op))==0
    return ops


def restricted(ops, indices):
    return [p[np.ix_(indices,indices)] for p in ops]


def hamiltonian(ops, coupling, multipliers):
    return sum(j*m*p for j,m,p in zip(coupling,multipliers,ops))


def unitary(h,t):
    e,v=np.linalg.eigh(h)
    return (v*np.exp(-1j*t*e))@v.conj().T


def rings(s,n):
    plus,sx,sy,_=spin(s)
    shift=np.roll(np.eye(n),1,axis=0)
    forward=np.kron(shift,-1j*plus/s)
    generator=(forward+forward.conj().T)/2
    errors=[]
    for k in 2*np.pi*np.arange(n)/n:
        marker=np.exp(-1j*k*np.arange(n))/np.sqrt(n)
        embedding=np.kron(marker[:,None],np.eye(int(2*s+1)))
        wanted=(np.cos(k)*sy+np.sin(k)*sx)/s
        errors.append(float(np.max(abs(generator@embedding-embedding@wanted))))
    return max(errors)


def prep_channels(ops, js, factors, time, psi):
    src=np.outer(psi,psi.conj())
    rho=np.zeros_like(src,dtype=complex)
    for ms,w in factors:
        u=unitary(hamiltonian(ops,js,ms),time)
        rho+=w*u@src@u.conj().T
    return rho


def full_readout(cfg,ops,couplings,ground,mixed_time):
    s,lam=cfg["spin"],cfg["m"]/cfg["spin"]
    plus,sx,sy,sz=spin(s)
    dim=len(sx)
    ident=np.eye(dim)
    _,basis=np.linalg.eigh(np.sqrt(1-lam**2)*sx+lam*sy)
    ref=basis[:,-1]
    state=np.kron(np.kron(np.kron(ref,ref),ref),ground)
    def embed(i,operator,mat):
        slots=[ident,ident,ident]
        slots[i]=operator
        return np.kron(np.kron(np.kron(*slots[:2]),slots[2]),mat)
    H=sum(j*embed(i,sy/s,op) for i,(j,op) in enumerate(zip(couplings,ops)))
    def expectation(psi,op):
        return float(np.vdot(psi,op@psi).real)
    slopes=[]
    for i,(j,p) in enumerate(zip(couplings,ops)):
        pointer=embed(i,sz,np.eye(2))
        speed=expectation(state,1j*(H@pointer-pointer@H))
        predict=-j*np.sqrt(1-lam**2)*expectation(ground,p)
        assert abs(speed-predict)<1e-12
        slopes.append(speed)
    psi=unitary(H,mixed_time)@state
    reshaped=psi.reshape(-1,2)
    rho=reshaped.T@reshaped.conj()
    m,v=np.linalg.eigh(sy/s)
    weights=abs(v.conj().T@ref)**2
    factors=[([m[i] for i in labels],math.prod(weights[i] for i in labels))
             for labels in itertools.product(range(dim),repeat=3)]
    via_blocks=prep_channels(ops,couplings,factors,mixed_time,ground)
    assert np.max(abs(via_blocks-rho))<2e-12
    h0=hamiltonian(ops,couplings,[1,1,1])
    return dict(full_dimension=len(H), initial_pointer_slopes=slopes, multiplier_variance=float(weights@((m-lam)**2)),
                bare_matter_gain=float(np.trace(rho@h0).real-expectation(ground,h0)),
                final_matter_purity=float(np.trace(rho@rho).real))


def calc(cfg):
    s,m=cfg["spin"],cfg["m"]
    lam=m/s
    js=cfg["couplings"]
    ops=matter()
    pair=restricted(ops,[4,3])
    h0=hamiltonian(pair,js,[1,1,1])
    evals,v=np.linalg.eigh(h0)
    gap=evals[1]-evals[0]
    transfer_time=np.pi/(lam*gap)
    mixed_time=np.pi/gap
    matched=[lam]*3
    mismatched=[lam,1.,lam]
    rows=[]
    for q,ids in ((2,[4,3]),(1,[2,1]),(3,[6,5])):
        o=restricted(ops,ids)
        for mu in (matched,mismatched):
            h=hamiltonian(o,js,mu)
            u=unitary(h,transfer_time)
            rows.append(dict(Q=q,local_rates=mu,gap=float(np.ptp(np.linalg.eigvalsh(h))),
                             transferred_population=float(abs(u[1,0])**2)))
    joint=[([0,0,0],.5),([1,1,1],.5)]
    independent=[(labels,1/8) for labels in itertools.product((0,1),repeat=3)]
    cases=[]
    for name,ensemble in (("exact",[(matched,1)]),("common",joint),("independent",independent)):
        grd=prep_channels(pair,js,ensemble,mixed_time,v[:,0])
        coherence=prep_channels(pair,js,ensemble,mixed_time,(v[:,0]+v[:,1])/np.sqrt(2))
        cases.append(dict(preparation=name,initial_ground_bare_gain=float(np.trace(h0@grd).real-evals[0]),
                          initially_balanced_purity=float(np.trace(coherence@coherence).real),
                          initially_balanced_visibility=float(2*abs((v.conj().T@coherence@v)[0,1]))))
    old=[]
    for e in cfg["spectator_energies"]:
        tau=cfg["comparison_interval"]
        # Independently calibrate the sine device at zero spectator energy.
        old.append(dict(spectator_energy=e,old_frequency_calibrated_at_zero=lam*gap*np.cos(tau*e),
                        local_frequency=lam*gap))
    err=rings(s,cfg["ring_length"])
    assert err<1e-12 and abs(rows[0]["transferred_population"]-.64)<1e-12
    assert abs(cases[1]["initially_balanced_purity"]-.5)<1e-12
    return dict(local_ring_error=err,bare_pair_gap=gap,transfer_time=transfer_time,populations=rows,
                spectator=old,energy_diagnostic_time=mixed_time,reference_distributions=cases,
                coherent_local_pointers=full_readout(cfg,pair,js,v[:,0],mixed_time))


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,(float,int)):
        return math.isclose(a,b,abs_tol=2e-10,rel_tol=2e-8)
    return a==b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    checking=parser.parse_args().check
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    data=calc(cfg)
    dest=HERE/"results.json"
    if checking:
        assert close(data,json.loads(dest.read_text(encoding="utf8")))
    else:
        dest.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print("3477 OK")
