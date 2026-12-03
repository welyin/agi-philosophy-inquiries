"""Check the no-frame Helstrom operator by angular-momentum blocks, and fixed-axis drift."""
import argparse
import hashlib
import json
from fractions import Fraction as F
from math import factorial
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def three(site):
    return np.kron(np.kron(site,site),site)


def axes():
    phi = (1+np.sqrt(5))/2
    return np.array([[0,1,phi],[0,1,-phi],[1,phi,0],[1,-phi,0],[phi,0,1],[-phi,0,1]])/np.sqrt(1+phi**2)


def area_design():
    mu,weights=np.polynomial.legendre.leggauss(8)
    for val, weight in zip(mu,weights):
        for j in range(15):
            alpha=2*np.pi*j/15
            yield np.array([np.sqrt(1-val**2)*np.cos(alpha),np.sqrt(1-val**2)*np.sin(alpha),val]),weight/30


def solve():
    directions=axes()
    powers=[three(v) for v in directions]
    finite=sum(np.outer(v,v) for v in powers)/6
    continuous=sum(w*np.outer(three(v),three(v)) for v,w in area_design())
    delta=finite-continuous
    norm=F(16,525)
    assert abs(np.vdot(delta,delta).real-float(norm))<3e-15
    J=[]
    for k in range(3):
        generator=1j*np.cross(np.eye(3)[k],np.eye(3)).T
        gen=np.kron(generator,np.eye(9))+np.kron(np.eye(3),np.kron(generator,np.eye(3)))+np.kron(np.eye(9),generator)
        J.append(gen)
    val,U=np.linalg.eigh(sum(g@g for g in J))
    Q=U[:,abs(val-12)<1e-8]
    assert Q.shape==(27,7)
    small=Q.conj().T@delta@Q
    assert np.linalg.norm(delta-Q@small@Q.conj().T)<3e-14
    cas_delta=sum(g@g@delta-2*g@delta@g+delta@g@g for g in J)
    assert np.linalg.norm(cas_delta-42*delta)<1e-13
    single=[Q.conj().T@g@Q for g in J]
    joint=[np.kron(g,np.eye(7))+np.kron(np.eye(7),g) for g in single]
    e,Z=np.linalg.eigh(sum(g@g for g in joint))
    before_average=np.kron(small,small)
    block=[]
    for j in range(7):
        space=Z[:,abs(e-j*(j+1))<1e-8]
        assert space.shape[1]==2*j+1
        value=np.trace(space.conj().T@before_average@space).real/(2*j+1)
        target=norm*F((-1)**j*factorial(6)**2,factorial(6-j)*factorial(7+j))
        assert abs(value-float(target))<3e-15
        block.append(str(target))
    assert sum((2*j+1)*abs(F(v)) for j,v in enumerate(block))==norm
    assert sum((2*j+1)*F(v) for j,v in enumerate(block))==0

    n=directions[0]
    def drift(theta):
        skew=np.cross(n,np.eye(3)).T
        R=np.cos(theta)*np.eye(3)+(1-np.cos(theta))*np.outer(n,n)+np.sin(theta)*skew
        U=three(R)
        return np.trace(delta@U@delta@U.T)/float(norm)
    for theta in (0,0.19,np.pi/5,2*np.pi/5):
        assert np.isclose(drift(theta),(11+14*np.cos(5*theta))/25,atol=2e-14)
    return {"real_spin3_support_rank":7,"adjoint_Casimir":42,"total_J_scalar_eigenvalues_j0_through6":block,
            "degeneracies":[2*j+1 for j in range(7)],"other_zero_on_full_729":680,
            "trace_norm":str(norm),"equal_prior_Helstrom_success":str(F(1,2)+norm/4),
            "relative_drift_vertex_axis_36deg_contrast_factor":str(-F(3,25)),
            "relative_isotropic_axis_drift_first_contrast_zero_degrees":round(360/13,8)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(solve(),indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.check:
        if raw!=dest.read_bytes():
            raise SystemExit("2357 independent mismatch")
    else:
        with dest.open("xb") as fp:
            fp.write(raw)
    print("2357 independent",hashlib.sha256(raw).hexdigest()[:12])
