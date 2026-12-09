"""Independent inclusive band-eigenstate sum with a strained-gap force probe."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def matrix_set():
    mats = []
    for a in ("x","y"):
        for j in range(3):
            mat = np.zeros((8,8),complex)
            for bits in itertools.product((0,1),repeat=3):
                src = sum(b*(1<<(2-i)) for i,b in enumerate(bits))
                dest = src^(1<<(2-j))
                phase = (-1.)**sum(bits[:j])
                if a=="y":
                    phase *= 1j*(-1)**bits[j]
                mat[dest,src] = phase
            mats.append(mat)
    mats.append(np.diag([(-1)**int(k).bit_count() for k in range(8)]))
    return np.asarray(mats)


G = matrix_set()
I = np.eye(8)
P = (I+1j*G[3]@G[4])/2
AX = -1j*G[0]@G[1]@G[2]


def fixed_shell(m,E,b,n):
    lo = np.zeros(len(n))
    hi = np.full_like(lo,1.6*np.sqrt(E*E-m*m))
    for _ in range(54):
        radius=(lo+hi)/2
        vec=2*b*np.sin((n*radius[:,None])/(2*b))
        low = np.sum(vec**2,axis=1)<E*E-m*m
        lo=np.where(low,radius,lo)
        hi=np.where(low,hi,radius)
    return n*((lo+hi)/2)[:,None]


def observation(m,E,b,gamma,n,area,matrices,step):
    p=fixed_shell(m,E,b,n)
    linear=b*np.sin(p/b)
    even=2*b*np.sin(p/(2*b))**2
    coeff=np.column_stack([linear,even,np.full(len(n),m)])
    ham=np.einsum("nd,dij->nij",coeff,G)
    eig,vec=np.linalg.eigh(ham)
    assert np.max(abs(abs(eig)-E))<1.e-13
    left=vec[:,:,4:].conj().transpose(0,2,1)
    right=vec[:,:,:4]
    # The prepared events and their crystal momenta stay fixed when the arms move.
    def gap(u):
        ratios=np.exp(-gamma*np.expm1(np.array([u,-u,0.])))
        return 2*np.sqrt(np.sum((linear*ratios)**2+(even*ratios)**2,axis=1)+m*m)
    force=(gap(-step)-gap(step))/(2*step)
    hprime=(-gamma)*np.einsum("ni,ijk->njk",
               np.column_stack([linear[:,0],-linear[:,1],even[:,0],-even[:,1]]),G[[0,1,3,4]])
    projected=left@hprime@left.conj().transpose(0,2,1)
    expected=-force[:,None,None]*np.eye(4)/2
    assert np.max(abs(projected-expected))<8e-9
    norm_force = force/(2*E*gamma)
    slope=np.einsum("ni,ni->n",linear,n)/E
    density=np.einsum("ni,ni->n",p,p)/(slope*E*E)
    outputs=[]
    for D in matrices:
        moment=[]
        counts=[]
        for j,k in [(1,2),(2,0)]:
            O = (G[j]-1j*G[k])@D
            spin=np.sum(abs(left@O@right)**2,axis=(1,2))
            dR=(3/8)*area*density*spin
            counts.append(float(np.sum(dR)))
            moment.append(float(dR@norm_force))
        outputs.append(((moment[0]-moment[1])/2,counts))
    return outputs


def evaluate(order,step):
    cfg=read(HERE/"inputs.json")
    sp=read(HERE/cfg["matter_inputs"])
    wp=read(HERE/"../3683/inputs.json")
    masses=np.array(sp["relative_masses"])*sp["reference_electron_mass_MeV"]
    B=sp["minimum_hopping_MeV"]
    E=cfg["sum_energy_MeV"]/2
    gamma=read(HERE/cfg["shear_device"])["strain"]["gamma"]
    w=read(HERE/cfg["weak_results"])["weight_endpoints"]
    v,a=np.sqrt(2)*np.array([wp["ordinary_mu_vector_per_sqrt2"],wp["ordinary_mu_axial_per_sqrt2"]])
    ordinary=P@(v*I-a*AX)
    z,weight=np.polynomial.legendre.leggauss(order)
    phi=(np.arange(16)+.17)*2*np.pi/16
    n=np.stack(np.broadcast_arrays(np.sqrt(1-z[:,None]**2)*np.cos(phi),
                                   np.sqrt(1-z[:,None]**2)*np.sin(phi),z[:,None]),axis=-1).reshape(-1,3)
    area=np.repeat(weight/32,16)
    values=np.zeros((3,3))
    counts=np.zeros((3,2))
    for index,m in enumerate(masses):
        mats=[ordinary if index==0 else 0*I]
        for ws in w:
            mats.append(ordinary+np.sqrt(ws[0])*(I-P) if index==0 else np.sqrt(ws[index]/2)*I)
        for j,(value,c) in enumerate(observation(m,E,B,gamma,n,area,mats,step)):
            values[index,j]=value
            counts[j]+=c
    ordinary_value,total_A,total_B = values.sum(axis=0)
    row=(1-(masses/E)**2)**2.5/10
    analytic_ordinary=(v*v+a*a)*row[0]
    analytic_extras=np.asarray(w)@row
    np.testing.assert_allclose(total_A-ordinary_value,analytic_extras[0],rtol=3e-9)
    np.testing.assert_allclose(total_B-ordinary_value,analytic_extras[1],rtol=3e-9)
    np.testing.assert_allclose(ordinary_value,analytic_ordinary,rtol=3e-9)
    matrix=np.vstack([np.ones(3),np.sqrt(1-(masses/E)**2)*(1+.5*(masses/E)**2),row])
    u=wp["holdout_cm_MeV"]
    low_beta=math.sqrt(1-(2*masses[0]/u)**2)
    low_L=low_beta*(1+2*(masses[0]/u)**2)
    low_base=v*v*low_L+a*a*low_beta**3
    intervals=[]
    for j,ws in enumerate(w):
        count_band=wp["relative_rate_resolution"]*float(np.max(counts[1:]))
        shear_band=cfg["total_dimensionless_halfwidth"]
        # Exact trace; two central readings with independent absolute halfwidths.
        H=np.vstack([-np.eye(3),matrix[1],-matrix[1],row,-row])
        bound=np.r_[np.zeros(3),matrix[1]@ws+count_band,-matrix[1]@ws+count_band,
                    row@ws+shear_band,-row@ws+shear_band]
        vertices=[]
        for i,k in itertools.combinations(range(len(H)),2):
            system=np.vstack([np.ones(3),H[i],H[k]])
            if abs(np.linalg.det(system))<1.e-15:
                continue
            point=np.linalg.solve(system,[3.,bound[i],bound[k]])
            if np.all(H@point<=bound+1.e-12):
                vertices.append(low_base+low_L*point[0])
        intervals.append([min(vertices),max(vertices)])
    return dict(ordinary=ordinary_value,total=[total_A,total_B],extra=[total_A-ordinary_value,total_B-ordinary_value],
                analytic_total=(analytic_ordinary+analytic_extras).tolist(),
                full_count_along_x_and_y=counts[1:].tolist(),determinant=np.linalg.det(matrix),
                effective_low_total_intervals_given_count_and_force_tolerances=intervals)


def run():
    a=evaluate(12,2.e-5)
    b=evaluate(18,1.e-5)
    assert np.max(abs(np.asarray(a["total"])-b["total"]))<1e-9
    return b


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    ans=run()
    if args.write:
        (HERE/"independent_results.json").write_text(json.dumps(ans,indent=2)+"\n",encoding="utf8")
    if args.check:
        saved=read(HERE/"independent_results.json")
        assert ans.keys()==saved.keys()
        for key in ans:
            np.testing.assert_allclose(ans[key],saved[key],rtol=5e-9,atol=0)
        print("3685 independent spectral force, angular count and shear moment passed")
    else:
        print(json.dumps(ans,indent=2))
