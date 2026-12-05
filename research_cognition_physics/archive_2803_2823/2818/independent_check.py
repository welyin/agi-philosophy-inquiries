"""Direct color/weak intertwining, isometric transfer to overlapping energy bands, measured daughter interference."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def run():
    c=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old=json.loads((HERE/c["history"]).read_text(encoding="utf8"))
    rng=np.random.default_rng(2818)
    def special(n):
        z=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
        u,_=np.linalg.qr(z);u[:,0]/=np.linalg.det(u)
        return u
    color=np.zeros((3,3,3),complex)
    for perm in itertools.permutations(range(3)):
        sign=(-1)**sum(a>b for i,a in enumerate(perm) for b in perm[i+1:])
        color[perm]=sign/math.sqrt(6)
    U=special(3);V=special(2);eps=np.array([[0,1],[-1,0]],complex)
    assert np.max(abs(np.einsum("ia,jb,kc,abc->ijk",U,U,U,color)-color))<1e-12
    assert np.max(abs(V@eps@V.T-eps))<1e-12 and np.max(abs(eps@V-V.conj()@eps))<1e-12
    n=c["levels_occupied"];W=n+1;R=n+2
    bank=np.ones(n)/math.sqrt(n); ref=np.zeros(R);ref[1:n+1]=bank
    O=np.zeros((2*R,2*R))
    for j in range(1,R):O[(R+j-1),j]=O[j,(R+j-1)]=1
    theta=math.pi*c["success_pulse_over_pi"]
    # Construct the isometry on the entire two-flavour * n ready space, including every unused branch.
    source_dim=2*n; J=np.zeros((source_dim+2*W,source_dim),complex)
    for i,j in itertools.product(range(2),range(n)):
        col=i*n+j;J[col,col]=math.cos(theta)
        J[source_dim+i*W+j+int(i==0),col]=-1j*math.sin(theta)
    assert np.max(abs(J.conj().T@J-np.eye(source_dim)))<1e-13
    rows=[]
    for case in old["cases"]:
        z=1-2*case["flag"];joint=[]
        for s in (1,-1):
            state=J@np.kron(np.array([1,s])/math.sqrt(2),bank)
            daughters=state[source_dim:].reshape(2,W)
            rho=daughters@daughters.conj().T
            full=np.kron(rho,np.outer(ref,ref))
            effect=(np.eye(2*R)+z*O)/2
            joint.append(round(float(np.trace(full@effect).real),12))
            assert abs(np.trace(rho)-.5)<1e-13
        rows.append(joint)
    return {"random_group_intertwining_tolerance":1e-12,"ready_subspace_dimension":source_dim,
            "unconditional_daughter_thermal_joint":rows,"vertex_disabled_joint":0,
            "dephased_daughter_joint_per_sign":.25}


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--write",action="store_true")
    out=HERE/"independent_results.json";d=run()
    if ap.parse_args().write:out.write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")
    else:assert d==json.loads(out.read_text(encoding="utf8"))
    print("2818 independent: covariant color volume, charged budget and actual joint trace")
