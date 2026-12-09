"""Release a recoiling two-emitter system with the mechanical oscillator in its ground state."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def ladder(n):
    return np.diag(np.sqrt(np.arange(1,n)),1)


def exp_position(x,scale):
    levels,vectors = np.linalg.eigh(x)
    return (vectors*np.exp(1j*scale*levels))@vectors.T


def experiment(data,n,phase_y):
    mu=data["reduced_mass"]
    R0=np.array(data["natural_separation"])
    omega=np.sqrt(np.array(data["spring_constants"])/mu)
    p=np.array(data["direction_probabilities"])
    xmat=[(ladder(n)+ladder(n).T)/np.sqrt(2*mu*w) for w in omega]
    energies=np.add.outer(omega[0]*np.arange(n),omega[1]*np.arange(n))
    axes=[0,0,1,1]
    directions=[1,-1,1,-1]
    C=np.zeros((2,4),complex)
    displacements={}
    for a in range(2):
        for k,(axis,sign) in enumerate(zip(axes,directions)):
            q=(a-.5)*sign
            C[a,k]=np.sqrt(p[k])*np.exp(1j*q*R0[axis])*(phase_y if a==1 and axis==1 else 1)
            displacements[a,k]=exp_position(xmat[axis],q)
    H0=np.block([[np.zeros((2,2)),C],[C.conj().T,np.zeros((4,4))]])
    _, initial=np.linalg.eigh(H0)
    psi=np.zeros((6,n,n),complex)
    psi[:,0,0]=initial[:,0]
    recoil=1/(8*mu)

    def translate(w,U,axis):
        return U@w if axis==0 else w@U.T

    def act(w):
        h=w*energies
        h[2:]+=recoil*w[2:]
        for a in range(2):
            for k,axis in enumerate(axes):
                U=displacements[a,k]
                h[a]+=C[a,k]*translate(w[2+k],U,axis)
                h[2+k]+=C[a,k].conjugate()*translate(w[a],U.conj().T,axis)
        return h

    def record(w):
        shift=[0.,0.]
        for state in w:
            shift[0]+=np.vdot(state,xmat[0]@state).real
            shift[1]+=np.vdot(state,state@xmat[1].T).real
        reduced=w.reshape(6,-1)@w.reshape(6,-1).conj().T
        edge=np.sum(abs(w[:,-1,:])**2)+np.sum(abs(w[:,:,-1])**2)
        return {"displacement":shift,"photon_population":float(np.trace(reduced[2:,2:]).real),
                "purity_internal":float(np.sum(abs(reduced)**2)),"basis_edge_bound":edge,
                "norm":float(np.vdot(w,w).real),"energy":float(np.vdot(w,act(w)).real)}

    def force0(w):
        f=np.zeros(2)
        for a in range(2):
            for k,axis in enumerate(axes):
                q=(a-.5)*directions[k]
                f[axis]-=2*(1j*q*C[a,k]*np.vdot(w[a],translate(w[2+k],displacements[a,k],axis))).real
        return f.tolist()

    results={"0":record(psi)}
    initial_force=force0(psi)
    elapsed=0
    for requested in data["times"]:
        for _ in range(round((requested-elapsed)/data["time_step"])):
            # Taylor series of the fixed Hermitian projected Hamiltonian.
            term=psi
            updated=psi.copy()
            for power in range(1,21):
                term=(-1j*data["time_step"]/power)*act(term)
                updated+=term
            psi=updated
        elapsed=requested
        results[str(requested)]=record(psi)
    assert all(abs(row["norm"]-1)<2e-11 and abs(row["energy"]-results["0"]["energy"])<2e-11
               for row in results.values())
    return {"n":n,"initial_interaction_force":initial_force,"times":results}


def all_results(params):
    out={}
    for ph in [1,-1]:
        results=[experiment(params,n,ph) for n in params["cutoffs"]]
        last=str(params["times"][-1])
        assert max(abs(np.subtract(results[0]["times"][last]["displacement"],
                                   results[-1]["times"][last]["displacement"])))<2e-6
        out[str(ph)]=results
    return out


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-9,abs_tol=3e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    out=all_results(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf8")))
    dest=HERE/"independent_results.json"
    if args.check:
        assert equal(out,json.loads(dest.read_text(encoding="utf8")))
        print("3404 finite-mass autonomous recoil, contrast, norm and energy verified.")
    else:
        dest.write_text(json.dumps(out,indent=2)+"\n",encoding="utf8")
