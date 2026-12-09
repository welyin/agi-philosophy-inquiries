"""Two distinguishable cargoes test diagonal versus independent tetrahedral permutations."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
DELTA=1.15
J=.32
U=.85
SLOPE=.6
I4=np.eye(4)
SINGLET=np.ones((4,4))/4
TRIPLET=I4-SINGLET
CONTACT=np.diag(np.eye(4).ravel())
RIGHT=np.diag([0,1])
HOP=J*np.kron([[0,1],[1,0]],np.eye(16))
LOCK=np.kron(np.eye(2),DELTA*(np.kron(SINGLET,I4)+np.kron(I4,SINGLET)))
MEET=np.kron(RIGHT,CONTACT)
U0=np.array([1,-1,0,0])/np.sqrt(2)
U1=np.array([0,0,1,-1])/np.sqrt(2)


def parity(p):
    return sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))%2


def sample(internalB):
    h=HOP+LOCK+U*MEET
    eig,v=np.linalg.eigh(h)
    init=np.kron([1,0],np.kron(U0,internalB))
    c=v.T@init
    when=np.pi/(2*J)
    psi=v@(np.exp(-1j*eig*when)*c)
    curr=psi.reshape(2,4,4)
    right=curr[1]
    hit=np.vdot(right,right).real
    rhoA=right@right.conj().T/hit
    schmidt=np.linalg.svd(right/np.sqrt(hit),compute_uv=False)
    e_hop,e_lock,contact=[np.vdot(psi,op@psi).real for op in (HOP,LOCK,MEET)]
    np.testing.assert_allclose(e_hop+e_lock+U*contact,0,atol=1e-13)
    # Integrate the actual contact operator analytically, retaining degeneracies.
    de=eig[:,None]-eig[None,:]
    phases=when*np.exp(1j*de*when/2)*np.sinc(de*when/(2*np.pi))
    contact_time=np.sum(c[:,None].conj()*c[None,:]*(v.T@MEET@v)*phases).real
    return dict(transfer_probability=hit,cooccupied_real_port_probability=contact,
                contact_probability_given_transfer=contact/hit,
                held_force=-SLOPE*contact,clamp_impulse=-SLOPE*contact_time,
                hopping_energy=e_hop,uniform_mode_energy=e_lock,contact_energy=U*contact,
                mean_work_to_switch_off_hop_and_contact=-e_hop-U*contact,
                conditional_A_purity=np.trace(rhoA@rhoA).real,
                conditional_two_cargo_negativity=(schmidt.sum()**2-1)/2)


def compute():
    ids=list(range(4))
    permutations=[I4[:,list(p)] for p in itertools.permutations(ids) if parity(p)==0]
    assert len(permutations)==12
    for p in permutations:
        both=np.kron(p,p)
        np.testing.assert_allclose(both.T@CONTACT@both,CONTACT)
    std=np.linalg.eigh(TRIPLET)[1][:,1:]
    enc=np.kron(std,std)
    sub=enc.T@CONTACT@enc
    spectrum=np.linalg.eigvalsh(sub)
    np.testing.assert_allclose(spectrum,[0]*5+[.5]*3+[.75],atol=1e-14)
    values,modes=np.linalg.eigh(sub)
    aligned=enc.T@np.kron(U0,U0)
    weight=np.abs(modes.T@aligned)**2
    cluster_weights=[weight[np.isclose(values,x)].sum() for x in [0,.5,.75]]
    np.testing.assert_allclose(cluster_weights,[1/6,1/2,1/3])
    rabi=np.sqrt(J**2+(U*values/2)**2)
    locked_hit=np.sum(weight*(J/rabi*np.sin(rabi*np.pi/(2*J)))**2)
    distinct=sample(U1)
    np.testing.assert_allclose(distinct["transfer_probability"],1,atol=1e-13)
    np.testing.assert_allclose(distinct["cooccupied_real_port_probability"],0,atol=1e-13)
    return dict(tag_gap=DELTA,transfer_coupling=J,contact_energy=U,contact_slope=SLOPE,
                reference_time=np.pi/(2*J),group_size=len(permutations),
                contact_eigenvalues_tightly_locked=np.round(spectrum,12).tolist(),
                aligned_projected_sector_weights=cluster_weights,
                infinite_lock_aligned_transfer=locked_hit,
                same_preparation=sample(U0),one_cargo_even_permuted=distinct)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=2e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=compute()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(data,json.loads(path.read_bytes()))
        print("3633 independent OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
