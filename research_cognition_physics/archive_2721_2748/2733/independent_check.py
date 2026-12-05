"""Independent direct spectral integration of the finite autonomous Hamiltonian."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def exp_h(h, t):
    v, w = np.linalg.eigh(h)
    return (w*np.exp(-1j*t*v)) @ w.conj().T


def expectation(op, state):
    return float(np.trace(op @ state).real)


def dephase(state, labels):
    labels=np.array(labels)
    return state*(labels[:,None]==labels[None,:])


def run():
    rng=np.random.default_rng(2733)
    rows=[]
    q=.31
    x=.073
    z=.136*np.exp(.45j)
    p=q-x
    pair=np.diag([1-2*q+x,p,p,x]).astype(complex)
    pair[1,2]=z
    pair[2,1]=z.conjugate()
    X=np.array([[0.,1.],[1.,0.]])
    active=np.diag([0.,1.])
    blank=np.eye(2)-active
    a=2*np.sqrt(2)*np.pi
    for L in (1,2,4):
        nf=L+1
        nsys=4*nf
        nW=np.tile(np.arange(nf),4)
        nB=np.repeat([0,1,0,1],nf)
        N=np.repeat([0,1,1,2],nf)
        M=nW+nB
        h0=np.diag(.8*N+.27*M)
        Id=np.eye(nsys)
        S=np.diag(np.ones(L),1)
        A=np.zeros((4,4),dtype=complex)
        A[1,2]=1j*np.exp(.32j)
        chi=np.angle(A[1,2])
        ladder=np.kron(A,S)
        g=ladder+ladder.conj().T
        H=np.kron(h0,np.eye(2))+np.kron(Id,X)+4*np.sqrt(2)*np.kron(g,active)
        assert np.allclose(H,H.conj().T)
        assert np.allclose(g@np.diag(M),np.diag(M)@g)
        assert np.allclose(g@np.diag(N),np.diag(N)@g)
        full=exp_h(H,np.pi)
        target=-(exp_h(h0,np.pi) @ exp_h(g,a))
        assert np.linalg.norm(full-np.kron(target,np.eye(2)),2)<2e-12
        rnd=rng.normal(size=(nf,nf))+1j*rng.normal(size=(nf,nf))
        sigma=rnd@rnd.conj().T
        sigma/=np.trace(sigma)
        state=np.kron(pair,sigma)
        base=expectation(np.diag(nB),state)
        flow=lambda rho: expectation(np.diag(nB),target@rho@target.conj().T) - expectation(np.diag(nB),rho)
        mixed=dephase(state,N*(L+2)+M)
        which=dephase(mixed,nW)
        c=np.diag(sigma,k=1).sum()
        edge=p*np.sin(a)**2*(sigma[-1,-1]-sigma[0,0]).real
        phase=-np.sin(2*a)*(np.exp(-1j*chi)*z*c).imag
        assert abs(base-q)<1e-12
        assert abs(flow(state)-edge-phase)<1e-12
        assert abs(flow(mixed)-flow(state))<1e-12 and abs(flow(which)-edge)<1e-12
        selected=[]
        labels=N*(L+2)+M
        for k in np.unique(labels):
            keep=(labels==k)
            branch=state*keep[:,None]*keep[None,:]
            if np.trace(branch).real==0:
                continue
            out=target@branch@target.conj().T
            assert abs(out[~keep,:]).max(initial=0)<1e-12
            selected.append(int(keep.sum()))
        arg=np.arange(1,nf+1)*np.pi/(nf+1)
        sine=np.sin(arg)
        sine/=np.linalg.norm(sine)
        assert abs(sine@S@sine-np.cos(np.pi/(L+2)))<1e-12
        # Probe timing error using a route independent of the return-time factorization.
        s=.079
        pert=exp_h(H,np.pi+s)
        probe=pert@np.kron(mixed,blank)@pert.conj().T
        pop=expectation(np.kron(Id,active),probe)
        w0=expectation(Id-g@g,mixed)
        pred=w0*np.sin(s)**2+(1-w0)*np.sin(3*s)**2/9
        assert abs(pop-pred)<2e-13 and pop<=np.sin(s)**2+1e-13
        rows.append({"max_battery_level":L,"legal_joint_sectors":len(selected),
            "flux_without_or_with_joint_charge_read":round(flow(mixed),10),
            "flux_after_extra_initial_battery_read":round(flow(which),10),
            "occupied_control_probability_at_t_plus_0_079":round(pop,10)})
    return {"round":2733,"autonomous_dense_matrix_checks":rows}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(run(), indent=2)+"\n").encode()
    dest=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert raw==dest.read_bytes()
    else:
        dest.write_bytes(raw)
    print("2733 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
