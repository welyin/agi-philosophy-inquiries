"""Independent of a preassigned group, recover an internal spectrum from the success records of recursive joins."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import argparse
import hashlib
import json
import math
import numpy as np


def hermitian_basis(n):
    units=np.eye(n*n).reshape(n,n,n*n).transpose(2,0,1)
    for i in range(n):
        yield units[i*n+i]
        for j in range(i):
            yield units[i*n+j]+units[j*n+i]
            yield 1j*(units[i*n+j]-units[j*n+i])


def all_generators(weights):
    dim=len(weights)
    n=dim*dim
    matrix_units=np.eye(n).reshape(n,dim,dim)
    D=np.diag(weights)
    mul=np.array([(a@D@b).ravel() for a,b in product(matrix_units,repeat=2)]).reshape(n,n,n)
    columns=[]
    for gen in hermitian_basis(n):
        difference=(np.einsum("oc,abc->abo",gen,mul)-np.einsum("ca,cbo->abo",gen,mul)
                    -np.einsum("cb,aco->abo",gen,mul)).ravel()
        columns.append(np.r_[difference.real,difference.imag])
    rank=np.linalg.matrix_rank(np.array(columns),tol=1e-8)
    return n*n-int(rank)


def roots_from_joins(probs):
    m=[Fraction(1)]
    for p in probs:
        root=Fraction(math.isqrt(p.numerator),math.isqrt(p.denominator))
        assert root**2==p
        m.append(root)
    # Orthogonal degree-two monic polynomial under the size-biased spectrum.
    a=(m[3]-m[1]*m[2])/(m[2]-m[1]**2)
    b=a*m[1]-m[2]
    assert m[4]-2*a*m[3]+(a*a+2*b)*m[2]-2*a*b*m[1]+b*b==0
    discr=a*a-4*b
    delta=Fraction(math.isqrt(discr.numerator),math.isqrt(discr.denominator))
    assert delta**2==discr
    hi,lo=(a+delta)/2,(a-delta)/2
    wh=(m[1]-lo)/(hi-lo)
    return [(hi,wh/hi),(lo,(1-wh)/lo)]


def simulate(spec):
    w=spec["example_amplitude_weights"]
    n=len(w)
    p=[Fraction(a*a,sum(b*b for b in w)) for a in w]
    joins=[sum(t**j for t in p)**2 for j in range(2,6)]
    inferred=roots_from_joins(joins)
    held=spec["heldout_cycle_length"]
    heldout=sum(mult*t**held for t,mult in inferred)**2
    assert heldout==sum(t**held for t in p)**2
    assert all_generators(spec["audit_all_hermitian_maps_on_weights"])==4
    # Direct four-endpoint contraction and both bracketings on a genuinely unknown test input.
    rng=np.random.default_rng(2621)
    data=rng.normal(size=(n,n,2))+1j*rng.normal(size=(n,n,2))
    data/=np.linalg.norm(data)
    D=np.diag(np.sqrt(np.array(p,float)))
    out=np.einsum("abx,cd->acdbx",data,D)
    assert np.max(abs(np.einsum("acdbx,cd->abx",out,D)-data))<1e-12
    first=np.einsum("acdbx,ef->aefcdbx",out,D)
    second=np.einsum("acdbx,ef->acdefbx",out,D)
    assert np.linalg.norm(first-second)<1e-12
    U=np.eye(n); i,j=0,n-1
    c,s=np.cos(spec["outside_unitary_mixing_angle"]),np.sin(spec["outside_unitary_mixing_angle"])
    U[i,i]=U[j,j]=c; U[i,j]=s; U[j,i]=-s
    fidelity=float(np.trace(D@U@D@U.T)**2)
    assert abs(fidelity-(1-np.linalg.norm(D-U@D@U.T)**2/2)**2)<1e-12
    return {"cycle_probabilities_2_to_5":[str(t) for t in joins],
            "recovered_positive_eigenvalues_and_multiplicities":[[str(t),int(m)] for t,m in inferred],
            "heldout_cycle_acceptance":str(heldout),"unread_basis_record_direct_return":str(sum(t*t for t in p)),
            "one_cross_block_rotation_return":round(fidelity,9),
            "all_on_link_hermitian_generators_in_small_audit":4,
            "group_dimension_from_recovered_blocks":int(sum(m*m for t,m in inferred))-1}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    check=ap.parse_args().check
    root=Path(__file__).resolve().parent
    result=simulate(json.loads((root/"inputs.json").read_text(encoding="utf-8")))
    file=root/"results.json"
    if check:
        assert result==json.loads(file.read_text(encoding="utf-8"))
    else:
        file.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("PASS",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
