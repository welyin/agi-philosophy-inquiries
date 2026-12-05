"""Construct full CAR matrices, test frame completeness and asymmetric missed strength."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def close(a,b,tol=2e-12):
    np.testing.assert_allclose(a,b,rtol=tol,atol=tol)


def annihilate(mode):
    out=np.zeros((64,64),complex)
    for i in range(64):
        if i >> mode & 1:
            out[i ^ (1<<mode),i]=(-1)**((i % (1<<mode)).bit_count())
    return out


OPS=[annihilate(i) for i in range(6)]


def current(f):
    return sum(f[p,n]*(OPS[p+3].conj().T @ OPS[n]) for p in range(3) for n in range(3))


def sector(n,p):
    return [i for i in range(64) if (i%8).bit_count()==n and (i>>3).bit_count()==p]


def diff(currents):
    return sum(c.conj().T@c-c@c.conj().T for c in currents)


def unitary(rng):
    a=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3))
    q,_=np.linalg.qr(a)
    return q


def spectral_tail(weights, pop, side):
    # Independently construct a final charge-sector Hamiltonian projector whose
    # isolated level lies just outside the physical line window.
    bright=weights/np.linalg.norm(weights)
    spare=np.zeros(64,complex)
    spare[next(i for i in side if abs(bright[i])<1e-12)]=1
    fraction=pop/np.vdot(weights,weights).real
    u=np.sqrt(fraction)*bright+np.sqrt(1-fraction)*spare
    H=1.1*np.outer(u,u.conj())
    tail=abs(np.vdot(u,weights))**2
    second=np.vdot(H@weights,H@weights).real
    close(tail,pop)
    close(second,1.21*pop)
    return tail,second


def run():
    rng=np.random.default_rng(2772)
    u,v=unitary(rng),unitary(rng)
    fs=[u@np.diag([1,2**-0.5,0])@v.conj().T,
        u@np.diag([0,1j*2**-0.5,1])@v.conj().T]
    cts=[current(f) for f in fs]
    sub=sector(2,1)
    op=diff(cts)[np.ix_(sub,sub)]
    close(op,np.eye(len(sub)))
    # Generic entangled old partner; no control, filtering or read on it.
    columns=rng.normal(size=(len(sub),5))+1j*rng.normal(size=(len(sub),5))
    columns/=np.linalg.norm(columns)
    rho=columns@columns.conj().T
    close(np.trace(rho@op),1)
    # Only neutron-side frame complete; one maximally mixed proton marginal hides it.
    bad=[]
    for i in range(3):
        f=np.zeros((3,3))
        f[0,i]=1
        bad.append(current(f))
    lops=diff(bad)[np.ix_(sub,sub)]
    spec=np.linalg.eigvalsh(lops)
    close([spec[0],spec[-1],np.trace(lops).real/len(sub)],[-1,2,1])
    # A single mother with known energy; both conjugate directions accounted independently.
    mother=np.eye(64,dtype=complex)[:,(1<<0)+(1<<1)+(1<<5)]
    c=current(np.eye(3))
    neg,pos=c@mother,c.conj().T@mother
    close([np.vdot(neg,neg),np.vdot(pos,pos)],[2,1])
    scale=0.63**2
    delta=0.08
    rows=[]
    for direction in ("n_to_p","p_to_n"):
        if direction=="n_to_p":
            lost_minus,h_minus=spectral_tail(neg,delta,sector(1,2))
            lost_plus,h_plus=0,0
        else:
            # The nuclear daughter is unique. Its real recoil partner supplies
            # two eigenstates in the same total charge sector.
            amp=np.array([np.sqrt(1-delta),np.sqrt(delta)])
            energies=np.array([0.,1.1])
            lost_plus=abs(amp[1])**2
            h_plus=np.linalg.norm(energies*amp)**2
            lost_minus,h_minus=0,0
        d_obs=scale*(1-lost_minus+lost_plus)
        lower,upper=d_obs/(1+h_plus),d_obs/(1-h_minus)
        assert lower-1e-12<=scale<=upper+1e-12
        if direction=="n_to_p":assert d_obs<scale
        else:assert d_obs>scale
        rows.append({"missing_direction":direction,"observed_difference":round(d_obs,9),
                     "certified_interval":[round(lower,9),round(upper,9)]})
    return {"checks":"PASS","full_fixed_sector_dimension":len(sub),
            "one_sided_frame_range":[-1,2],"unseen_partner_dimension":5,
            "physical_scale":scale,"asymmetric_aperture_tests":rows}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    blob=(json.dumps(run(),indent=2)+"\n").encode()
    target=Path(__file__).with_name("independent_results.json")
    if args.check:assert target.read_bytes()==blob
    else:
        with target.open("xb") as file:file.write(blob)
    print("2772 independent verified",hashlib.sha256(blob).hexdigest()[:12])
