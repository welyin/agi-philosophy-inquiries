"""Finite covariant emitter. The quadrature verifies the gate; it is not emitted."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def sphere(order):
    z, w = np.polynomial.legendre.leggauss(order)
    count = 2*order+1
    z = np.repeat(z,count)
    phi = np.tile(2*np.pi*np.arange(count)/count,order)
    transverse = np.sqrt(1-z*z)
    points = np.stack((transverse*np.cos(phi),transverse*np.sin(phi),z),axis=1)
    return points,np.repeat(w/(2*count),count),z,phi


def harmonics(degree, z, phi):
    """Orthonormal real harmonics for normalized solid angle."""
    p = {(0,0):np.ones_like(z)}
    for m in range(1,degree+1):
        p[m,m]=-(2*m-1)*np.sqrt(1-z*z)*p[m-1,m-1]
    for m in range(degree):
        p[m+1,m]=(2*m+1)*z*p[m,m]
        for ell in range(m+2,degree+1):
            p[ell,m]=((2*ell-1)*z*p[ell-1,m]-(ell+m-1)*p[ell-2,m])/(ell-m)
    columns=[]
    for ell in range(degree+1):
        columns.append(np.sqrt(2*ell+1)*p[ell,0])
        for m in range(1,ell+1):
            v = np.sqrt(2*(2*ell+1)*math.factorial(ell-m)/math.factorial(ell+m))*p[ell,m]
            columns.extend([v*np.cos(m*phi),v*np.sin(m*phi)])
    return np.column_stack(columns)


def run(n):
    pts,wt,z,phi=sphere(n+4)
    basis=harmonics(n,z,phi)
    dim=(n+1)**2
    lower=n**2
    assert np.allclose(basis.T@(wt[:,None]*basis),np.eye(dim))
    # Same maps T_i act on every arrival, including all previous coefficients.
    blocks=np.zeros((3,dim,dim))
    for i in range(3):
        blocks[i,:,:lower]=basis.T@((wt*pts[:,i])[:,None]*basis[:,:lower])
    w=blocks[:,:,:lower].reshape(3*dim,lower)
    assert np.max(abs(w.T@w-np.eye(lower)))<1e-10
    for ell in range(n):
        allowed=[level for level in [ell-1,ell+1] if level>=0]
        forbidden=np.array([i for level in range(n+1) if level not in allowed
                            for i in range(level**2,(level+1)**2)],int)
        assert np.max(abs(blocks[:,forbidden,ell**2:(ell+1)**2]),initial=0)<1e-10
    # Recursively build the purification, with no u labels or quadrature at runtime.
    state=np.eye(dim)[:,:1]
    coefficients=np.sqrt(wt)[:,None]
    ranks=[]
    for k in range(1,n+1):
        state=np.concatenate([block@state for block in blocks],axis=1)
        coefficients=np.concatenate([pts[:,i,None]*coefficients for i in range(3)],axis=1)
        gram=state.T@state
        exact=coefficients.T@coefficients
        assert np.max(abs(gram-exact))<1e-11
        rank=np.linalg.matrix_rank(state,tol=1e-9)
        assert rank==(k+1)*(k+2)//2
        ranks.append(int(rank))
    # No full high-dimensional matrix is needed for the invariant unitary:
    # (W+W*) exchanges two orthogonal equal-dimensional supports.
    next_blank=np.sum(abs(state[lower:,:])**2)
    predicted=2**n/math.comb(2*n,n)
    assert np.isclose(next_blank,predicted)
    return {"window":n,"fixed_memory_dimension":dim,"prefix_ranks":ranks,
            "fresh_half_spin_singlets":n,"exact_state_and_common_isometry_verified":True,
            "blank_on_next_call_probability":round(predicted,12)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    arg=parser.parse_args()
    data=(json.dumps([run(n) for n in (1,2,3,4,5)],indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if arg.check:
        if path.read_bytes()!=data:
            raise SystemExit("Stored output differs")
    else:
        with path.open("xb") as out:
            out.write(data)
    print(hashlib.sha256(data).hexdigest()[:12])
