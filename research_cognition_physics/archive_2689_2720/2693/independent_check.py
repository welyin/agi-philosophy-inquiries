"""Check actual three-qubit effects and separate full-denominator delivery readouts."""
import argparse
import json
from pathlib import Path

import numpy as np

I=np.eye(2, dtype=complex)
pauli=(I[::-1].copy(), np.array([[0,-1j],[1j,0]]), np.diag([1,-1]))
base=np.stack([(op.T/np.sqrt(2)).reshape(-1) for op in (I,*(1j*p for p in pauli))],axis=1)
assert np.allclose(base.conj().T@base,np.eye(4))


def effect():
    h=np.zeros((8,8),complex)
    for j,p in enumerate(pauli,1):
        t=np.outer(base[:,0],base[:,j].conj())
        h+=np.kron(t+t.conj().T,p)
    return (np.eye(8)+h/np.sqrt(3))/2


def shipped_probability(u, r):
    # i chooses which component we read on the unknown probe. For each sign and
    # routing test compute the original "flag zero and left receives" probability.
    rho=(I+sum(z*p for z,p in zip(r,pauli)))/2
    total=0.
    for i in range(3):
        j,k=(i+1)%3,(i+2)%3
        for s in (-1,1):
            weight=np.trace((I+s*pauli[i])@rho).real/2
            for addr,recv in ((s*pauli[j],-pauli[k]),(s*pauli[k],pauli[j])):
                prepared,accept=(I+addr)/2,(I+recv)/2
                chance=np.trace(accept@u@prepared@u.conj().T).real/4
                total+=weight*chance/6
    return total


def main():
    f=effect()
    rng=np.random.default_rng(2693)
    errors=[]
    for _ in range(100):
        axis=rng.normal(size=3)
        axis/=np.linalg.norm(axis)
        theta=rng.uniform(0.01,0.73)
        q0=np.cos(theta)
        q=np.sin(theta)*axis
        u=q0*I+1j*sum(z*p for z,p in zip(q,pauli))
        j=(u.T/np.sqrt(2)).reshape(-1,1)
        embed=np.kron(j,I)
        induced=embed.conj().T@f@embed
        expected=I/2+q0/np.sqrt(3)*sum(z*p for z,p in zip(q,pauli))
        errors.append(np.linalg.norm(induced-expected))
        for r in (axis,-axis):
            errors.append(abs(shipped_probability(u,r) - (1/8+q0*q@r/12)))
    vals=np.linalg.eigvalsh(f)
    assert vals[0]>=-1e-12 and vals[-1]<=1+1e-12
    assert max(errors)<1e-12
    return {"round":2693,"physical_basis_checks":100,"independent_errors":len(errors),
            "largest_residual_rounded":round(float(max(errors)),12),
            "joint_effect_eigenvalues":np.round(vals,10).tolist()}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    result=main()
    path=Path(__file__).with_name("independent_results.json")
    if check:
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2693 independent",result["largest_residual_rounded"],result["independent_errors"])
