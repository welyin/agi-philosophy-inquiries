"""Dense same-center left swap, entropic slope and the physical two-copy work."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np


def expg(h,beta):
    ev,b=np.linalg.eigh(h)
    w=np.exp(-beta*(ev-ev.min()))
    return (b*(w/w.sum()))@b.conj().T


def logh(rho):
    ev,b=np.linalg.eigh(rho)
    return (b*np.log(ev))@b.conj().T


def entropy(r):
    return -np.trace(r@logh(r)).real


def product(r):
    t=r.reshape(2,2,2,2)
    a=np.einsum("aczy->az",t*(np.eye(2)[None,:,None,:]))
    c=np.trace(t,axis1=0,axis2=2)
    return np.kron(a,c)


def mutual(r):
    return entropy(product(r))-entropy(r)


def controlled_swap(r):
    two=np.kron(r,r)
    perm=[]
    # each copy has a center q and two full transverse matter bits.
    for q,a,c,p,b,d in itertools.product(range(2),repeat=6):
        mapped=(q,b,c,p,a,d) if p==q else (q,a,c,p,b,d)
        perm.append(np.ravel_multi_index(mapped,(2,)*6))
    out=two[np.ix_(perm,perm)]
    return out,np.trace(out.reshape(8,8,8,8),axis1=1,axis2=3)


def run():
    rng=np.random.default_rng(2750)
    hs=[]
    for _ in range(2):
        z=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
        hs.append((z+z.conj().T)/4)
    beta=.81
    sectors=[expg(h,beta) for h in hs]
    factor=[product(r) for r in sectors]
    rows=[]
    for prob in (.5,.21,.03):
        ps=[prob,1-prob]
        r=np.zeros((8,8),dtype=complex);hbig=r.copy()
        for k in (0,1):
            sl=slice(4*k,4*(k+1))
            r[sl,sl]=ps[k]*sectors[k]
            hbig[sl,sl]=hs[k]+k*.65*np.eye(4)
        out,one=controlled_swap(r)
        diff=out-np.kron(r,r)
        W=np.trace(diff@(np.kron(hbig,np.eye(8))+np.kron(np.eye(8),hbig))).real
        val=0.; initial=0.; final=0.
        ds=1e-5
        for k in (0,1):
            rho=sectors[k];mu=factor[k];p=ps[k]
            r_out=one[4*k:4*k+4,4*k:4*k+4]/p
            assert np.allclose(r_out,(1-p)*rho+p*mu)
            val+=p*p*np.trace((rho-mu)@(logh(rho)-logh(mu))).real
            initial+=p*mutual(rho);final+=p*mutual((1-ds)*rho+ds*r_out)
        assert abs(beta*W/2-val)<1e-12
        assert abs((initial-final)/ds-val)<1e-5
        rows.append({"q0_probability":prob,"conditional_mutual_information":round(initial,9),
                     "beta_total_work_over_two":round(float(beta*W/2),9),
                     "actual_swap_slope":round((initial-final)/ds,7)})
    # If a present interaction lives only in a rare q, work scales quadratically.
    k=0
    j=np.trace((sectors[k]-factor[k])@(logh(sectors[k])-logh(factor[k]))).real
    rare=[round(float(j*x*x),11) for x in (.1,.05,.01)]
    assert abs(rare[0]-4*rare[1])<1e-10
    return {"round":2750,"noncommuting_two_sector_checks":rows,"rare_only_interaction":rare}


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    p=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert raw==p.read_bytes()
    else:
        p.write_bytes(raw)
    print("2750 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
