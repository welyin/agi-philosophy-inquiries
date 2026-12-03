"""Exchange of identical electrons in two equal-virtuality pion four-lepton configurations."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def dirac_basis():
    x=np.array([[0,1],[1,0]],complex)
    y=np.array([[0,-1j],[1j,0]],complex)
    z=np.diag([1.,-1.])
    i=np.eye(2)
    zero=np.zeros((2,2))
    sigma=np.stack([x,y,z])
    gamma=[np.diag([1.,1.,-1.,-1.])]
    gamma.extend(np.block([[zero,s],[-s,zero]]) for s in sigma)
    return sigma,np.array(gamma)


SIGMA,GAMMA=dirac_basis()
SIGN=np.array([1.,-1.,-1.,-1.])


def epsilon():
    result=np.zeros((4,4,4,4))
    for perm in itertools.permutations(range(4)):
        swaps=sum(a>b for a,b in itertools.combinations(perm,2))
        result[perm]=(-1)**swaps
    return result


LEVI=epsilon()


def dot(a,b):
    return (a*SIGN) @ b


def spinors(p,m):
    small=np.tensordot(p[1:],SIGMA,axes=1)/(p[0]+m)
    large=np.eye(2)
    return tuple(math.sqrt(p[0]+m)*x for x in (np.vstack([large,small]),np.vstack([small,large])))


def vertices(p,m):
    u,v=spinors(p,m)
    for spin,sign in [(u,1),(v,-1)]:
        slash=np.tensordot(p*SIGN,GAMMA,axes=1)
        assert np.allclose(spin@spin.conj().T@GAMMA[0],slash+sign*m*np.eye(4))
    return u.conj().T@GAMMA[0],v


def kinematic(a,m):
    b=.5-a
    # q^2 for every unlike-charge pair equals its massive regular-tetrahedron value.
    product=(1/12)-(m*m/3)
    longitudinal=math.sqrt(product-a*b)
    rx=math.sqrt(a*a-m*m-longitudinal**2)
    ry=math.sqrt(b*b-m*m-longitudinal**2)
    return np.array([[a,rx,0,longitudinal],[b,0,ry,-longitudinal],
                     [a,-rx,0,longitudinal],[b,0,-ry,-longitudinal]])


def evaluate(p,m):
    spin=[vertices(k,m) for k in p]

    def piece(i,j,k,l):
        q=p[i]+p[j]
        t=p[k]+p[l]
        assert np.isclose(dot(q,q),dot(t,t))
        tensor=np.einsum('abrs,r,s->ab',LEVI,q,t)/(dot(q,q)*dot(t,t))
        ji=np.stack([spin[i][0]@g@spin[j][1] for g in GAMMA])
        jk=np.stack([spin[k][0]@g@spin[l][1] for g in GAMMA])
        assert np.max(abs(np.einsum('a,amn->mn',q*SIGN,ji)))<1e-12
        return np.einsum('ab,aij,bkl->ijkl',tensor,ji,jk)

    d=piece(0,1,2,3)
    x=piece(0,3,2,1).transpose(0,3,2,1)
    direct=float(np.vdot(d,d).real+np.vdot(x,x).real)
    interference=float(-2*np.vdot(d,x).real)
    full=float(np.vdot(d-x,d-x).real)
    assert np.isclose(direct+interference,full)
    return direct,interference,full


def compute():
    m=.51099895/134.9768
    rows={}
    memory={}
    for a in (.25,.20,.22):
        p=kinematic(a,m)
        assert np.allclose(p.sum(axis=0),[1,0,0,0])
        qvals=[dot(p[i]+p[j],p[i]+p[j]) for i in (0,2) for j in (1,3)]
        assert np.allclose(qvals,1/6+4*m*m/3)
        untagged=evaluate(p,m)
        phase=np.sum((p[:,1]+1j*p[:,2])**2/(p[:,0]-p[:,3]))
        assert abs(phase.imag)<1e-13
        memory[str(a)]=round(float(phase.real),10)
        # Spin sums make the result invariant under exchanging either two equal charges.
        assert np.allclose(untagged,evaluate(p[[2,1,0,3]],m))
        rows[str(a)]=[round(x,10) for x in untagged]
    ref=rows["0.25"]
    shifted=rows["0.2"]
    ratios=[shifted[0]/ref[0],shifted[2]/ref[2]]
    contrasts=[]
    for eta in (0,.5,1):
        ratio=(shifted[0]+eta*shifted[1])/(ref[0]+eta*ref[1])
        recovered=(shifted[0]-ratio*ref[0])/(ratio*ref[1]-shifted[1])
        assert abs(recovered-eta)<1e-12
        third=rows["0.22"]
        contrasts.append(round((third[0]+recovered*third[1])/(ref[0]+recovered*ref[1]),10))
    return {"round":2429,"lepton_mass_over_pion":round(m,12),
            "unlike_virtualities_over_M2":round(1/6+4*m*m/3,12),
            "columns":["two_tagged_diagonals","exchange_interference","coherent_weight"],
            "rows_at_energy_fraction_each_electron":rows,"ordinary_memory_in_units_2GE_over_Rc4":memory,
            "independent_third_bin_ratio_for_eta_0_half_1":contrasts,
            "phase_space_density_ratios_tagged_and_coherent":[round(x,10) for x in ratios]}


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    args=cli.parse_args()
    path=Path(__file__).with_name("independent_results.json")
    payload=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    if args.check or path.exists():
        assert path.read_bytes()==payload
    else:
        path.write_bytes(payload)
    print("2429 independent",hashlib.sha256(payload).hexdigest()[:12])


if __name__=="__main__":
    main()
