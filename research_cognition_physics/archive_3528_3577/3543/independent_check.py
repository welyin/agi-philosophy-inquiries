"""Remote movable hopping in a fully connected half-filled four-site Hubbard ring."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"independent_inputs.json").read_bytes())


def states(L):
    occ=range(L)
    modes=lambda u,d: sum(1<<(2*i) for i in u)+sum(1<<(2*i+1) for i in d)
    return [modes(u,d) for u in itertools.combinations(occ,L//2)
            for d in itertools.combinations(occ,L//2)]


def hop(basis,i,j):
    index={s:k for k,s in enumerate(basis)}
    out=np.zeros((len(index),len(index)))
    for b,s in enumerate(basis):
        for spin in (0,1):
            to,fr=2*i+spin,2*j+spin
            if not (s>>fr)&1 or (s>>to)&1:
                continue
            t=s^(1<<fr)
            fermion_sign=(-1)**((s% (1<<fr)).bit_count()+(t%(1<<to)).bit_count())
            out[index[t^(1<<to)],b]=fermion_sign
    return out


def calculate():
    L=CFG["sites"]
    basis=states(L)
    pairs=np.array([sum(((s>>(2*i))&3)==3 for i in range(L)) for s in basis])
    # In site-ordered modes, a pair creation or an onsite spin lowering carries even parity.
    eta=np.array([(-1.)**sum(i for i in range(L) if ((s>>(2*i))&3)==3)
                  if pairs[k]==L//2 else 0 for k,s in enumerate(basis)])
    spin=(pairs==0).astype(float)
    eta/=np.linalg.norm(eta)
    spin/=np.linalg.norm(spin)
    edges=[hop(basis,i,(i+1)%L) for i in range(L)]
    local=edges[1]+edges[1].T
    results=[]
    for flux in CFG["flux_over_pi"]:
        bonds=[np.exp(1j*np.pi*flux*(i==L-1))*b for i,b in enumerate(edges)]
        bonds=[b+b.conj().T for b in bonds]
        Hspin=CFG["onsite_U"]*np.diag(pairs)-CFG["hopping"]*sum(bonds)
        force_variance=np.linalg.norm(bonds[-1]@eta)**2
        assert abs(force_variance-2*L/(L-1)*math.sin(math.pi*flux)**2)<1e-12
        assert max(np.linalg.norm(b@spin) for b in bonds)<1e-12
        if flux!=.5:
            assert max(np.linalg.norm(b@eta) for b in bonds)<1e-12
        shots=[]
        for levels in CFG["phonon_cutoffs"]:
            number=np.diag(np.arange(levels))
            annih=np.diag(np.sqrt(np.arange(1,levels)),k=1)
            x=annih+annih.T
            H=np.kron(Hspin,np.eye(levels))+np.kron(np.eye(len(basis)),CFG["remote_oscillator_omega"]*number)
            H-=CFG["remote_coupling"]*np.kron(local,x)
            v,U=np.linalg.eigh(H)
            ground=np.eye(levels)[:,0]
            psi=np.kron(eta,ground)
            coeff=U.conj().T@psi
            out=[]
            for t in CFG["sample_times"]:
                state=U@(np.exp(-1j*t*v)*coeff)
                m=state.reshape(len(basis),levels)
                prob=np.sum(abs(m)**2,axis=0)
                n=float(prob@np.arange(levels))
                assert abs(np.vdot(state,H@state).real-np.vdot(psi,H@psi).real)<1e-10
                if flux!=.5:
                    assert n<1e-20
                out.append(n)
            shots.append(out)
        assert max(abs(np.array(shots[0])-shots[1]))<3e-7
        results.append({"flux_over_pi":flux,"initial_boundary_bond_variance":force_variance,
                        "remote_mean_occupation":shots[1],
                        "max_cutoff_change":max(abs(np.array(shots[0])-shots[1]))})
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    dest=HERE/"independent_results.json"
    result=calculate()
    if parser.parse_args().check:
        old=json.loads(dest.read_bytes())
        assert len(result)==len(old)
        for a,b in zip(result,old):
            assert a.keys()==b.keys() and all(np.allclose(a[k],b[k],rtol=2e-7,atol=1e-11) for k in a)
        print("3543 eta-spin sector, flux closure and remote oscillator verified")
    else:
        dest.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
