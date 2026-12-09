"""Four-state Kramers pair, shear and the energy-dependent physical bridge check."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
I=np.eye(2,dtype=complex)
SIG=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]],complex)
REF=np.vstack([np.zeros(3),np.eye(3)])-.25
BASE=np.linalg.norm(REF,axis=1)
K0=P["kappa_reference"]
COUP=np.array(P["bare_reference_t_beta"])*np.sinh(K0*BASE)
RATIO=P["contact_amplitude_ratio_A_over_B"]
OBL=np.array(P["lab_holdout_direction"],float);OBL/=np.linalg.norm(OBL)
DIRECTIONS=np.vstack([np.eye(3),OBL])


def geometry(shear):
    f=np.eye(3)
    f[0,1]=shear
    return f,np.linalg.norm(REF@f.T,axis=1)


def params(shear,e=0.,barrier=None):
    f,length=geometry(shear)
    k=K0 if barrier is None else K0*math.sqrt(1-e/barrier)
    weight=COUP*(k/K0)/np.sinh(k*length)
    diagonal=COUP*((k/K0)/np.tanh(k*length)-1/np.tanh(K0*BASE))
    site=np.array(P["onsites_reference"])+np.array([RATIO,1/RATIO])*sum(diagonal)
    angle=np.array(P["spin_angles_at_reference"])*length/BASE
    scalar=weight*np.cos(angle)
    spin=np.vstack([np.zeros(3),np.eye(3)])*(weight*np.sin(angle))[:,None]
    return f,site,scalar,spin


def bloch(shear,lab,e=0.,barrier=None,aa=0.):
    f,site,scalar,spin=params(shear,e,barrier)
    phase=np.r_[1,np.exp(-1j*f.T@lab)]
    bridge=(phase@scalar)*I+1j*np.tensordot(phase@spin,SIG,axes=1)
    a0=site[0]*I+2*aa*np.sin((f.T@lab)[0])*SIG[0]
    return np.block([[a0,bridge.conj().T],[bridge,site[1]*I]])


def metric(shear,e=0.,barrier=None):
    f,site,u,b=params(shear,e,barrier)
    u0,v0=u.sum(),b.sum(axis=0)
    r=math.sqrt(((site[1]-site[0])/2)**2+u0**2+v0@v0)
    m=(u0*b[1:]-u[1:,None]*v0+np.cross(v0,b[1:])).T
    lab=m@f.T
    return site.mean()+np.array([-r,r]),lab.T@lab/r**2,np.linalg.det(m)


def velocities(tensor):
    norms=np.sqrt(np.einsum("ni,ij,nj->n",DIRECTIONS,tensor,DIRECTIONS))
    group=tensor@OBL/norms[-1]
    angle=np.degrees(np.arccos(np.clip(OBL@group/np.linalg.norm(group),-1.,1.)))
    return dict(axes_and_oblique=norms.tolist(),oblique_group=group.tolist(),
                ray_normal_angle_deg=angle)


def energy_root(fn):
    lo,hi=-5.,5.
    assert fn(lo)<0 and fn(hi)>0
    for _ in range(63):
        mid=(lo+hi)/2
        if fn(mid)>0:hi=mid
        else:lo=mid
    return (lo+hi)/2


def bridge_results(shear,barrier):
    out=[]
    dq=1e-5
    for cone in [0,1]:
        rhs=lambda ee:metric(shear,ee,barrier)[0][cone]
        center=energy_root(lambda ee:ee-rhs(ee))
        de=1e-5
        z=1/(1-(rhs(center+de)-rhs(center-de))/(2*de))
        _,g,_=metric(shear,center,barrier)
        record=velocities(z**2*g)
        def branch(en,pos,idx):
            return en-np.linalg.eigvalsh(bloch(shear,pos,en,barrier))[idx]
        lo=energy_root(lambda ee:branch(ee,dq*OBL,2*cone))
        hi=energy_root(lambda ee:branch(ee,dq*OBL,2*cone+1))
        approx=(hi-lo)/(2*dq)
        assert abs(approx-record["axes_and_oblique"][-1])<1e-7
        record.update(center=center,node_residue=z,finite_split_check=approx)
        out.append(record)
    return dict(barrier=barrier,lower=out[0],upper=out[1],
                difference_oblique_speed=out[1]["axes_and_oblique"][-1]-out[0]["axes_and_oblique"][-1],
                difference_ray_angle_deg=out[1]["ray_normal_angle_deg"]-out[0]["ray_normal_angle_deg"])


def four_state(shear):
    f,site,scalar,spin=params(shear)
    centers,g,det=metric(shear)
    res=dict(onsites=site.tolist(),lengths=geometry(shear)[1].tolist(),
             scalar_link_parts=scalar.tolist(),vector_link_lengths=np.linalg.norm(spin,axis=1).tolist(),
             centers=centers.tolist(),determinant_of_m=det,lab_metric=g.tolist(),**velocities(g))
    theta=np.kron(np.eye(2),1j*SIG[1])
    hold=[]
    for mag in P["finite_lab_momenta_in_that_direction"]:
        lab=mag*OBL
        h=bloch(shear,lab)
        assert np.max(abs(theta@h.conj()@theta.conj().T-bloch(shear,-lab)))<1e-12
        en,vec=np.linalg.eigh(h)
        mean=site.mean()
        assert np.max(abs(en+en[::-1]-2*mean))<1e-12
        velocities_n=[]
        for ax in np.eye(3):
            step=1e-5
            deriv=(bloch(shear,lab+step*ax)-bloch(shear,lab-step*ax))/(2*step)
            velocities_n.append(np.diag(vec.conj().T@deriv@vec).real)
        rays=np.array(velocities_n).T
        assert np.max(abs(rays+rays[::-1]))<1e-10
        bad=np.linalg.eigvalsh(bloch(shear,lab,aa=P["TR_even_AA_spin_hopping"]))
        hold.append(dict(magnitude=mag,energies=en.tolist(),group_velocities=rays.tolist(),
                         same_side_pair_sum_difference=bad[3]+bad[0]-bad[1]-bad[2]))
    res["finite_holdout"]=hold
    vals=np.linalg.eigvalsh(bloch(shear,1e-6*OBL,aa=P["TR_even_AA_spin_hopping"]))
    res["with_AA_oblique_speeds"]=(np.diff(vals)[[0,2]]/2e-6).tolist()
    return res


def compute():
    sh=P["shear_Fxy"]
    return dict(four_state_unsheared=four_state(0.),four_state_sheared=four_state(sh),
                finite_bridges=[bridge_results(sh,v) for v in P["continuous_bridge_heights"]])


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for u,v in zip(a,b):compare(u,v)
    else:
        assert math.isclose(a,b,rel_tol=3e-7,abs_tol=3e-9),(a,b)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    res=compute()
    dest=HERE/"results.json"
    if args.check:
        compare(res,json.loads(dest.read_text(encoding="utf-8")))
        print("3377 shear, Kramers cones, reflected velocities and physical bridge roots passed")
    else:
        dest.write_text(json.dumps(res,allow_nan=False,indent=2)+"\n",encoding="utf-8")
