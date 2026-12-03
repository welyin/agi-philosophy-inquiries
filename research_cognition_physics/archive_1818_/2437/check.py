"""Two paid excitations couple to the same original four-site spin history."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy

import numpy as np


def reduced_packets(operators, psi):
    # Emission branches aa, ac, ca, cc, each with actual amplitude 1/2.
    p,b = operators
    vectors = np.stack([b@p@psi, p@psi, b@psi, psi])/2
    return vectors @ vectors.conj().T


def main_result():
    here = Path(__file__).resolve().parent
    previous=runpy.run_path(str(here.parent/"2434/check.py"))
    source=json.loads((here.parent/"2434/source_results.json").read_bytes())
    assert source["used_addresses"]==["LLL","LRL","RRL","RLL"]
    assert source["same_work_store_history"][2]==[0,3,0]
    swap,pulse=previous["swap"],previous["pulse"]
    h=sum(np.eye(16)-swap(i,j) for i in range(4) for j in range(i+1,4))/2
    energies,basis=np.linalg.eigh(h)
    q=basis[:,np.isclose(energies,3)]
    p=q.conj().T@swap(0,1)@q
    r=q.conj().T@swap(1,2)@q
    x=(2*r+p)/np.sqrt(3)
    y=1j*(p@r-r@p)/np.sqrt(3)
    coupling=r+(2-np.sqrt(3))*p
    lam,eigen=np.linalg.eigh(coupling)
    v=(eigen*np.exp(-1j*np.pi*lam/(2*np.max(lam))))@eigen.conj().T
    assert np.allclose(v.conj().T@r@v,x)
    assert np.allclose(x@p,1j*y)
    one=np.array([0.,1,-1,0])/np.sqrt(2)
    seed=q.conj().T@np.kron(one,one)
    rows=[]
    for sign in (1,-1):
        psi=pulse(r,sign*np.pi/4)@seed
        out=reduced_packets((p,r),psi)
        assert np.allclose(out.diagonal(),.25)
        g=4*out[1,2]
        assert np.allclose(g,-.5-.75j*sign)
        early=out.reshape(2,2,2,2).trace(axis1=1,axis2=3)
        late=out.reshape(2,2,2,2).trace(axis1=0,axis2=2)
        independent=np.kron(early,late)
        assert np.isclose(4*independent[1,2],-1/32)
        assert np.allclose(2*early[0,1],-.25) and np.allclose(2*late[0,1],.125)
        rows.append({"sign":sign,"g_real":round(g.real,6),"g_imag":round(g.imag,6),
                     "matched_independent_g":"-1/32"})
    # Check each remote readout Kraus on a spin entangled with a passive partner.
    unknown=np.array([.1,.4j,.3+.2j,-.7],complex)
    unknown/=np.linalg.norm(unknown)
    total=np.zeros((2,2),complex)
    for a in (1,-1):
        for b in (1,-1):
            k=(-1j*b*p+a*x)/4
            projector=(np.eye(2)+a*b*y)/2
            corrected=p@k
            emitted=np.kron(corrected,np.eye(2))@unknown
            expected=(-1j*b/2)*np.kron(projector,np.eye(2))@unknown
            assert np.allclose(emitted,expected)
            total+=k.conj().T@k
    assert np.allclose(total,np.eye(2)/2)
    for k in (np.eye(2)/2, x@p/2):
        assert np.allclose(k.conj().T@k,np.eye(2)/4)
    lost=np.zeros((4,4),complex)
    spectator=unknown.reshape(2,2).T @ unknown.reshape(2,2).conj()
    for op in (np.eye(2),p,x,x@p):
        branch=np.kron(op,np.eye(2))@unknown/2
        lost+=np.outer(branch,branch.conj())
    assert np.allclose(lost,np.kron(np.eye(2)/2,spectator))
    # Correlation singular values for the crossed local dual-rail state.
    paulis=[np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]
    density=np.zeros((4,4),complex)
    density[1:3,1:3]=2*out[1:3,1:3]
    corr=np.array([[np.trace(density@np.kron(a,b)).real for b in paulis] for a in paulis])
    largest=np.linalg.eigvalsh(corr.T@corr)[-2:]
    assert np.isclose(1+np.sqrt(largest.sum()),1+np.sqrt(29)/4)
    return {"round":2437,"work_after_recapture_split":[1,1,1],
            "sectors_2_0__1_1__0_2":["1/4","1/2","1/4"],
            "registered_material_history":rows,"bare_optimal_CHSH_all_admitted":round(1+np.sqrt(29)/4,9),
            "common_unknown_sign_CHSH":round(1+np.sqrt(5)/2,9),
            "single_trial_sharp_read_probability_per_admitted_root":"1/2",
            "sharp_read_probability_per_fully_addressed_birth":"1/6",
            "helicity_discrimination_given_sharp_read":round((2+np.sqrt(3))/4,9),
            "physical_simultaneous_bond_ratio":round(2-np.sqrt(3),9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    target=Path(__file__).with_name("results.json")
    data=(json.dumps(main_result(),ensure_ascii=False,indent=2)+"\n").encode()
    if args.check or target.exists():
        assert target.read_bytes()==data
    else:
        target.write_bytes(data)
    print("2437 primary",hashlib.sha256(data).hexdigest()[:12])
