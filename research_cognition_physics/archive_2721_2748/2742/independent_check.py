"""Independent SWAP, pointer, original partner and entropy derivative tests."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


X=np.array([[0.,1.],[1.,0.]])
Y=np.array([[0.,-1j],[1j,0.]])
Z=np.diag([1.,-1.])


def rb(r):
    return (np.eye(2)+r[0]*X+r[1]*Y+r[2]*Z)/2


def logh(rho):
    w,v=np.linalg.eigh(rho)
    return (v*np.log(w))@v.conj().T


def entropy(rho):
    return -np.trace(rho@logh(rho)).real


def actual_transfer(initial,eta):
    # Two labelled stationary partner/source axes and an empty far slot.
    # SWAP explicitly sends source to distant slot and restores source to input blank.
    swap=np.eye(4)[[0,2,1,3]]
    start=np.kron(initial,np.diag([1.,0.]))
    swapped=swap@start@swap.T
    recv=np.trace(swapped.reshape(2,2,2,2),axis1=0,axis2=2)
    assert np.allclose(recv,initial)
    weights=np.array([[(1+eta)/2,(1-eta)/2],[(1-eta)/2,(1+eta)/2]])
    # registers: received cargo, early pointer, physical opening/closing outcome.
    iso=np.zeros((2,2,2,2))
    for j in (0,1):
        for y in (0,1):
            iso[j,y,y,j]=np.sqrt(weights[y,j])
    out=np.einsum("hyai,ij,kzbj->hyakzb",iso,recv,iso)
    reduced=np.einsum("hyaKya->hK",out)
    opens=np.einsum("hyahya->a",out).real
    return reduced,opens[1]


def phi(x):
    return np.arctanh(x)/x if x else 1.


def run():
    rng=np.random.default_rng(2742)
    largest_residual=0.
    gradient_error=0.
    beta=.7
    cases=[]
    for gap in (1.,2.):
        Gibbs=np.diag([1.,np.exp(-beta*gap)]);Gibbs/=np.trace(Gibbs)
        for eta in (.4,.8,1.):
            lam=np.sqrt(1-eta**2)
            f=lambda r: actual_transfer(rb(r),eta)[0]
            for _ in range(8):
                v=rng.normal(size=3)
                v=v*rng.uniform(.1,.8)/np.linalg.norm(v)
                rho=rb(v)
                out,area=actual_transfer(rho,eta)
                assert np.allclose(out,rb(v*np.array([lam,lam,1.])))
                assert np.isclose(area,(1-eta)/2+eta*rho[1,1])
                D=np.trace(out@(logh(out)-logh(Gibbs))).real
                Q=gap*(rho[1,1]-Gibbs[1,1]).real
                err=abs(entropy(out)-entropy(Gibbs)-beta*Q+D)
                largest_residual=max(largest_residual,err)
                vr=np.array([lam*v[0],lam*v[1],v[2]])
                pred=phi(np.linalg.norm(v))*v-phi(np.linalg.norm(vr))*vr*np.array([lam,lam,1.])
                for j,h in enumerate(np.eye(3)):
                    step=1e-5
                    extra=lambda w:entropy(f(w))-entropy(rb(w))
                    numeric=(extra(v+step*h)-extra(v-step*h))/(2*step)
                    gradient_error=max(gradient_error,abs(numeric-pred[j]))
            dr=.02/gap
            pop=Gibbs[1,1]+dr
            output=np.diag([1-pop,pop])
            _, opening=actual_transfer(output,eta)
            _, old=actual_transfer(Gibbs,eta)
            cases.append({"gap":gap,"gain":eta,"same_source":.02,"area_increment":round(opening-old,7)})
    assert largest_residual<1e-12 and gradient_error<2e-8
    # Independent fixed-area family. Increasing transverse coherence gives strictly more excess entropy.
    z=.35
    eta=.8
    xs=[0.,.15,.3,.6]
    table=[]
    for x in xs:
        state=rb([x,0.,z])
        out,area=actual_transfer(state,eta)
        table.append((area,entropy(out)-entropy(state)))
    assert np.ptp([x[0] for x in table])<1e-12 and np.all(np.diff([x[1] for x in table])>0)
    # Independent spectator Choi receipt: copy the actual pointer, then trace it and its physical shutter.
    off=np.sqrt(1-eta*eta)
    mats=[np.diag(np.sqrt([(1+eta)/2,(1-eta)/2])),
          np.diag(np.sqrt([(1-eta)/2,(1+eta)/2]))]
    bell=np.array([1.,0,0,1.])/np.sqrt(2)
    prob=sum(abs(bell@np.kron(np.eye(2),k)@bell)**2 for k in mats)
    assert np.isclose(prob,(1+off)/2)
    return {"round":2742,"same_energy_distinct_gain":cases,
            "fixed_opening_entropy_witnesses":[[round(a,7),round(v,9)] for a,v in table],
            "bell_receipt_at_gain_0_8":round(float(prob),8),"gradient_checks":144}


def main():
    p=argparse.ArgumentParser();p.add_argument("--check",action="store_true")
    args=p.parse_args()
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert raw==path.read_bytes()
    else:
        path.write_bytes(raw)
    print("2742 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
