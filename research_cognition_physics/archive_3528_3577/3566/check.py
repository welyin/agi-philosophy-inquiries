"""Two mobile endpoint labels and one full s,p_x,p_y binding partner on a plane."""
import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def shifts(v,axis):
    out=np.zeros_like(v)
    left=[slice(None)]*v.ndim
    right=left.copy()
    left[axis]=slice(1,None)
    right[axis]=slice(None,-1)
    out[tuple(left)]=v[tuple(right)]
    out[tuple(right)]+=v[tuple(left)]
    return out


def solve(c,n,q,model):
    a,w,omega,delta=(c[k] for k in ("hop_length","orbital_width","role_exchange","p_detuning"))
    hop=omega*np.exp(-a*a/(4*w*w))
    grid=a*np.arange(-n,n+1)
    x,y=np.meshgrid(grid,grid,indexing="ij")
    r2=x*x+y*y
    overlap=omega/(np.sqrt(2)*w)*np.exp(-r2/(4*w*w))*(r2<=c["interaction_range"]**2)
    vx,vy=overlap*x,overlap*y
    eg=(delta-np.sqrt(delta**2+4*(vx*vx+vy*vy)))/2
    st=np.stack([np.ones_like(x),-vx/(delta-eg),-vy/(delta-eg)],axis=-1)
    st/=np.linalg.norm(st,axis=-1,keepdims=True)
    coeff=2*hop*np.cos(np.array(q)/2)
    start=np.exp(-r2/3.)[...,None]
    if model=="full":
        start=start*st

    def apply(v):
        if model=="projected":
            parent=st*v
            out=8*hop*v.copy()+eg[...,None]*v
            out-=np.sum(st*(coeff[0]*shifts(parent,0)+coeff[1]*shifts(parent,1)),
                        axis=-1,keepdims=True)
            return out
        out=8*hop*v-coeff[0]*shifts(v,0)-coeff[1]*shifts(v,1)
        if model=="full":
            out[:,:,0]+=vx*v[:,:,1]+vy*v[:,:,2]
            out[:,:,1]+=vx*v[:,:,0]+delta*v[:,:,1]
            out[:,:,2]+=vy*v[:,:,0]+delta*v[:,:,2]
        else:
            out+=eg[:,:,None]*v
        return out

    # Lowest Ritz vector accessed from the real bound-state preparation.
    current=start/np.linalg.norm(start)
    previous=np.zeros_like(current)
    basis=[]
    diag=[]
    off=[]
    for j in range(c["krylov_order"]):
        basis.append(current)
        new=apply(current)
        al=np.vdot(current,new).real
        diag.append(al)
        new-=al*current
        if j:
            new-=off[-1]*previous
        bt=np.linalg.norm(new)
        if j==c["krylov_order"]-1 or bt<1e-13:
            break
        off.append(bt)
        previous,current=current,new/bt
    tri=np.diag(diag)+np.diag(off,1)+np.diag(off,-1)
    _,modes=np.linalg.eigh(tri)
    state=np.zeros_like(start)
    for weight,vector in zip(modes[:,0],basis):
        state+=weight*vector
    state/=np.linalg.norm(state)
    e=np.vdot(state,apply(state)).real
    residual=np.linalg.norm(apply(state)-e*state)
    threshold=8*hop-2*coeff.sum()
    if model=="projected":
        state=st*state
    # Include the exterior neighbor sites when assessing the zero-extended residual.
    tail=sum(coeff[d]**2*(np.linalg.norm(np.take(state,0,axis=d))**2+
                          np.linalg.norm(np.take(state,-1,axis=d))**2) for d in range(2))
    sx=np.vdot(state,shifts(state,0)).real
    p_occ=np.linalg.norm(state[:,:,1:])**2 if state.shape[-1]>1 else 0.
    return {"energy":e,"two_node_threshold":threshold,"binding":threshold-e,
            "plane_residual_for_compact_trial":np.sqrt(residual**2+tail),
            "radius_rms":np.sqrt(np.sum(r2[:,:,None]*abs(state)**2)),
            "p_partner_fraction":p_occ,"x_shift_sum":sx},state


def unrelaxed_energy(c,state,q,strain):
    a,w,omega,delta=(c[k] for k in ("hop_length","orbital_width","role_exchange","p_detuning"))
    n=(state.shape[0]-1)//2
    grid=a*np.arange(-n,n+1)
    x,y=np.meshgrid(grid,grid,indexing="ij")
    active=x*x+y*y<=c["interaction_range"]**2
    x,y=x*np.exp(strain),y*np.exp(-strain)
    factor=omega/(np.sqrt(2)*w)*np.exp(-(x*x+y*y)/(4*w*w))*active
    coupling=2*np.sum(np.real(state[:,:,0].conj()*(x*state[:,:,1]+y*state[:,:,2]))*factor)
    diagonal=delta*np.linalg.norm(state[:,:,1:])**2
    for d,scale in enumerate([np.exp(strain),np.exp(-strain)]):
        hop=omega*np.exp(-(a*scale)**2/(4*w*w))
        diagonal-=2*hop*np.cos(q[d]/2)*np.vdot(state,shifts(state,d)).real
    return coupling+diagonal


def strength(c,state,q):
    step=1.e-5
    return (unrelaxed_energy(c,state,q,-step)-unrelaxed_energy(c,state,q,step))/(2*step)


def certified_trial():
    # Upper bound at the registered a=1/4, detuning=1, width^2=1/2, omega=sqrt(e).
    f=Fraction
    assert (1-f(15,32*256))**(-256)<f(8,5)
    l=10
    c=f(2,5)
    vectors={}
    norm=onsite=f(0)
    for i in range(-l,l+1):
        for j in range(-l,l+1):
            x,y=f(i,4),f(j,4)
            phi=(1-f(abs(i),l))*(1-f(abs(j),l))
            r2=x*x+y*y
            vec=(phi,-c*x*phi,-c*y*phi)
            vectors[i,j]=vec
            norm+=sum(z*z for z in vec)
            onsite+=phi**2*r2*(c*c-2*c*(1+(1-r2)/32)**16)
    kin=f(0)
    for (i,j),v in vectors.items():
        for ii,jj in ((i+1,j),(i,j+1)):
            w=vectors.get((ii,jj),(0,0,0))
            kin+=sum((z-zz)**2 for z,zz in zip(v,w))
    bound=(2*f(8,5)*kin+onsite)/norm
    assert bound < -f(11,100)
    return float(bound)


def compute(c):
    a=c["hop_length"]
    hop=c["role_exchange"]*np.exp(-a**2/(4*c["orbital_width"]**2))
    assert abs(a-.25)<1e-12 and abs(c["orbital_width"]**2-.5)<1e-12
    assert abs(c["role_exchange"]**2-np.e)<1e-12 and c["p_detuning"]==1 and c["interaction_range"]>=4
    out={"certified_energy_upper_bound":certified_trial(),"common_node_hopping":hop,"twice_free_node_mass":1/(hop*a*a)}
    for model in ("full","projected","static_surface"):
        n=c["half_boxes"][-1]
        row,phi=solve(c,n,[0,0],model)
        smaller,_=solve(c,c["half_boxes"][0],[0,0],model)
        row["box_energy_change"]=abs(smaller["energy"]-row["energy"])
        row["moving_pair_mass"]=2/(a*a*hop*row["x_shift_sum"])
        assert row["binding"]>0.10 and row["box_energy_change"]<5e-5
        assert row["plane_residual_for_compact_trial"]<.001
        q=c["withheld_impulse"]
        final,other=solve(c,n,q,model)
        kick=np.exp(.5j*q[0]*np.arange(-n,n+1))[:,None,None]*phi
        row["lowest_line_shift"]=final["energy"]-row["energy"]
        row["kick_line_probability"]=abs(np.vdot(other,kick))**2
        row["total_work_pushing_one_node"]=hop*(1-np.cos(q[0]))*row["x_shift_sum"]
        row["work_above_reference_line"]=row["total_work_pushing_one_node"]-row["lowest_line_shift"]
        if model=="full":
            base_force=strength(c,phi,[0,0])
            xforce=strength(c,kick,q)-base_force
            ky=[0,q[0]]
            kicked_y=np.exp(.5j*q[0]*np.arange(-n,n+1))[None,:,None]*phi
            yforce=strength(c,kicked_y,ky)-base_force
            assert abs(xforce+yforce)<2e-8
            predicted=a*a/(2*c["orbital_width"]**2)*row["total_work_pushing_one_node"]
            np.testing.assert_allclose(xforce,predicted,rtol=2e-8,atol=2e-9)
            row.update(directional_shear_change_after_x_kick=xforce,
                       directional_shear_change_after_y_kick=yforce,
                       shear_on_postselected_line=strength(c,other,q)-base_force)
        out[model]=row
    return out


def verify(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:
            verify(a[key],b[key])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-6,atol=2e-9)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    data=compute(cfg)
    target=HERE/"results.json"
    if p.parse_args().check:
        verify(data,json.loads(target.read_bytes()))
    else:
        target.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
