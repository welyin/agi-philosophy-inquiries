"""Soft intraband emission, full charged current and band-velocity enclosures."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


ROOT=Path(__file__).resolve().parent
P=json.loads((ROOT/"inputs.json").read_text("utf8"))
OLD=json.loads((ROOT/P["material"]).read_text("utf8"))
J,t,kappa=OLD["active_hopping"],OLD["relay_arm"],OLD["inverted_parallel_exchanges"]
SIGNS=np.array(list(itertools.product((-1,1),repeat=3)))
SPIN=np.array([[[0,1],[1,0]],[[0,-1j],[1j,0]],[[1,0],[0,-1]]])
assert J==t==1


def band(k,m):
    k=np.asarray(k)
    s,c=np.sin(k),np.cos(k)
    a=np.sum(s*s,axis=-1)
    b=2*np.sum(1-c,axis=-1)
    d=kappa*m
    gap=np.sqrt((d*d-m*m-a)**2+4*b*((d-m)**2+a))
    tr=d*d+m*m+a+2*b
    x=2*((d*m+b)**2+d*d*a)/(tr+gap)
    en=np.sqrt(x)
    v=s*((d*d-x)[...,None]*c+2*(d*m+b-x)[...,None])/(en*gap)[...,None]
    return en,v


def solve(f,lo,hi):
    left=f(lo)
    assert left*f(hi)<=0
    for _ in range(53):
        mid=(lo+hi)/2
        if f(mid)*left>0:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def lower(x):
    return x-1e-12*(1+np.abs(x))


def upper(x):
    return x+1e-12*(1+np.abs(x))


def interval_velocity(lo,hi,m):
    # Coordinates are w_i=1-cos(k_i), each in [0,2]. Independent interval
    # operations enlarged on both sides. Nonnegative exact quantities clipped.
    def error_range(z):
        return lower(z),upper(z)
    def add(p,q):
        return lower(p[0]+q[0]),upper(p[1]+q[1])
    def neg(p):
        return -p[1],-p[0]
    def mul(p,q):
        products=np.broadcast_arrays(p[0]*q[0],p[0]*q[1],p[1]*q[0],p[1]*q[1])
        return lower(np.minimum.reduce(products)),upper(np.maximum.reduce(products))
    def square(p):
        near=np.where((p[0]<=0)&(p[1]>=0),0,np.minimum(abs(p[0]),abs(p[1])))
        far=np.maximum(abs(p[0]),abs(p[1]))
        return np.maximum(0,lower(near*near)),upper(far*far)
    def sum3(p):
        return (lower(lower(p[0][:,0]+p[0][:,1])+p[0][:,2]),
                upper(upper(p[1][:,0]+p[1][:,1])+p[1][:,2]))
    def column(p):
        return p[0][:,None],p[1][:,None]
    c=(lower(1-hi),upper(1-lo))
    c2=square(c)
    s2=(np.maximum(0,lower(1-c2[1])),np.minimum(1,upper(1-c2[0])))
    a=sum3(s2)
    b=mul((2.,2.),sum3((lo,hi)))
    mass=error_range(m)
    d=mul((kappa,kappa),mass)
    m2,d2=square(mass),square(d)
    discr=add(square(add(add(d2,neg(m2)),neg(a))),
              mul(mul((4.,4.),b),add(square(add(d,neg(mass))),a)))
    gr=(np.sqrt(np.maximum(0,discr[0])),np.sqrt(np.maximum(0,discr[1])))
    gr=(np.maximum(0,lower(gr[0])),upper(gr[1]))
    tr=add(add(m2,d2),add(a,mul((2.,2.),b)))
    det=add(square(add(mul(d,mass),b)),mul(d2,a))
    denom=add(tr,gr)
    x=(np.maximum(m2[0],lower(lower(2*det[0])/denom[1])),
       upper(upper(2*det[1])/denom[0]))
    coef=add(mul(column(add(d2,neg(x))),c),column(mul((2.,2.),add(add(mul(d,mass),b),neg(x)))))
    numer=sum3(mul(s2,square(coef)))
    bot=mul(x,discr)
    good=bot[0]>0
    vmax=np.full(len(lo),np.inf)
    vmax[good]=upper(numer[1][good]/bot[0][good])
    return vmax


def bound(m,limit,caps,active=(0,1,2)):
    lo,hi=np.zeros((1,3)),np.array([caps],float)
    count=0
    max_leaf=0.
    for depth in range(21):
        v2_bound=interval_velocity(lo,hi,m)
        good=v2_bound<lower(limit*limit)
        if np.any(good):
            max_leaf=max(max_leaf,float(np.max(v2_bound[good])))
            count+=np.count_nonzero(good)
        if np.all(good):
            return dict(v_upper=math.sqrt(max_leaf),dyadic_leaves=int(count),depth=depth)
        lo,hi=lo[~good],hi[~good]
        mid=(lo+hi)/2
        new_lo,new_hi=[],[]
        for seq in itertools.product((False,True),repeat=len(active)):
            mask=np.zeros(3,bool)
            mask[list(active)]=seq
            new_lo.append(np.where(mask,mid,lo))
            new_hi.append(np.where(mask,hi,mid))
        lo,hi=np.concatenate(new_lo),np.concatenate(new_hi)
    raise ValueError("unresolved interval")


def orbitals(k,m):
    h=np.zeros((100,100),complex)
    cur=np.zeros((3,100,100),complex)
    diagonal=np.repeat([m,-m],2).tolist()+np.repeat([-kappa*m,kappa*m],48).tolist()
    np.fill_diagonal(h,diagonal)
    odd=np.einsum("i,ijk->jk",np.sin(k),SPIN)
    h[:2,2:4]=h[2:4,:2]=odd
    for i in range(3):
        cur[i,:2,2:4]=cur[i,2:4,:2]=np.cos(k[i])*SPIN[i]
    for tau in range(2):
        cols=slice(2*tau,2*tau+2)
        for index,signs in enumerate(SIGNS):
            row=4+48*tau+6*index
            rows=slice(row,row+2)
            val=np.einsum("i,ijk->jk",signs*np.expm1(1j*signs*k),SPIN)/np.sqrt(8)
            h[rows,cols]=val
            h[cols,rows]=val.conj().T
            for i in range(3):
                derivative=1j*np.exp(1j*signs[i]*k[i])*SPIN[i]/np.sqrt(8)
                cur[i,rows,cols]=derivative
                cur[i,cols,rows]=derivative.conj().T
    return h,cur


def exact_vertex(k,q,m):
    hf,_=orbitals(k-q,m)
    hi,_=orbitals(k,m)
    _,cur=orbitals(k-q/2,m)
    hat=2*np.sin(q/2)
    assert np.max(abs(np.einsum("i,ijk->jk",hat,cur)-(hi-hf)))<1e-13
    qu=hat/np.linalg.norm(hat)
    def states(h,momentum):
        levels,vec=np.linalg.eigh(h)
        E,v=band(momentum,m)
        sel=abs(levels-E)<1e-9
        assert np.sum(sel)==2
        return vec[:,sel]
    ui,uf=states(hi,k),states(hf,k-q)
    projected=uf.conj().T@cur@ui
    tr=np.einsum("i,ijk->jk",qu,projected)
    perp=projected-qu[:,None,None]*tr
    return float(np.sum(abs(perp)**2)/2)


def dark_readout(c):
    m=P["flat_transition"]["mass"]
    delta=kappa*m
    rows=[]
    for qy in P["flat_transition"]["q_y"]:
        q=np.array([0.,qy,0.])
        omega=2*c*math.sin(qy/2)
        x=solve(lambda x:band(np.array([x,0.,0.]),m)[0]-delta-omega,1.2,1.6)
        k=np.array([x,0.,0.])
        hi,_=orbitals(k,m)
        hf,_=orbitals(k-q,m)
        _,cur=orbitals(k-q/2,m)
        ei,ui=np.linalg.eigh(hi)
        ef,uf=np.linalg.eigh(hf)
        initial=ui[:,abs(ei-delta-omega)<1e-8]
        final=uf[:,abs(ef-delta)<1e-8]
        assert initial.shape[1]==2 and final.shape[1]==46
        strength=np.sum(abs(final.conj().T@cur[[0,2]]@initial)**2)/2
        rows.append(dict(q_y=qy,k_x=x,group_velocity_x=float(band(k,m)[1][0]),
                         mode_energy=omega,dark_transverse_weight=float(strength)))
    return rows


def run():
    prior=json.loads((ROOT/P["plain_sea"]).read_text("utf8"))
    second=json.loads((ROOT/P["reconnected"]).read_text("utf8"))
    third=json.loads((ROOT/P["interacting_rings"]).read_text("utf8"))
    ring=next(v for v in third["sweep"] if v["U"]==P["U"])
    e0=prior["coexisting_three_e_M_ratio"][0]
    cfg=json.loads((ROOT/Path(P["interacting_rings"]).parent/"inputs.json").read_text("utf8"))
    eps=[e0,e0+second["original_gain"]["added_electric"],e0+2*cfg["replicas_per_face"]*ring["one_axis_electric"]]
    c=np.sqrt([prior["coexisting_three_e_M_ratio"][2],second["original_gain"]["combined_speed_squared"],ring["wave_ratio"]])
    names=["original","rewired","U8"]
    rows=[]
    for item in prior["rows"]:
        m=item["m"]
        proofs=dict(whole_zone=bound(m,P["global_speed_bound"],[2,2,2]),
                    shared_window=bound(m,P["soft_window_speed_bound"],[P["soft_window_radius"]**2/2]*3))
        if m==.8:
            proofs["heavy_axis"]=bound(m,P["heavy_axis_speed_bound"],[2,0,0],(0,))
        rays={}
        for raw in P["directions"]:
            v=np.array(raw)/np.linalg.norm(raw)
            radius=np.arange(P["ray_scan_intervals"]+1)*np.pi/(max(v)*P["ray_scan_intervals"])
            _,vel=band(radius[:,None]*v,m)
            speeds=np.linalg.norm(vel,axis=1)
            curves={}
            for key,threshold in zip(names,c):
                ix=np.where((speeds[:-1]>threshold)!=(speeds[1:]>threshold))[0]
                curves[key]=[solve(lambda x:np.linalg.norm(band(x*v,m)[1])-threshold,
                                   radius[i],radius[i+1]) for i in ix]
            rays["".join(map(str,raw))]=curves
        rows.append(dict(m=m,proofs=proofs,ray_crossings=rays))
    emit=P["emitter"]
    direction=np.array(emit["direction"])/np.linalg.norm(emit["direction"])
    sideways=np.array(emit["normal_plane_vector"])/np.linalg.norm(emit["normal_plane_vector"])
    k=emit["radius"]*direction
    m=emit["mass"]
    E,v=band(k,m)
    speed=np.linalg.norm(v)
    cones={}
    for key,opt,dielectric in zip(names,c,eps):
        if opt>=speed: continue
        soft_angle=math.acos(opt/speed)
        s=float(speed**2-opt**2)
        results=[]
        for mag in P["test_q_magnitudes"]:
            def vector(theta):
                return mag*(direction*math.cos(theta)+sideways*math.sin(theta))
            def mismatch(theta):
                q=vector(theta)
                return E-band(k-q,m)[0]-opt*np.linalg.norm(2*np.sin(q/2))
            theta=solve(mismatch,0,np.pi/2)
            q=vector(theta)
            results.append(dict(q=mag,angle_degrees=math.degrees(theta),
                                projected_squared_current=exact_vertex(k,q,m),
                                mode_energy=float(opt*np.linalg.norm(2*np.sin(q/2)))))
        cones[key]=dict(soft_angle_degrees=math.degrees(soft_angle),soft_squared_current=s,
                        conditional_dGamma_dq=s/(4*np.pi*dielectric*opt*speed),
                        finite_q_nearest_neighbor_Maxwell_reference=results)
    L=P["box_side"]
    dk=2*np.pi/L
    index=np.rint(k/dk).astype(int)
    kbox=index*dk
    packet=[]
    for shift in itertools.product((-1,0,1),repeat=3):
        kk=kbox+dk*np.array(shift)
        packet.append(float(np.linalg.norm(band(kk,m)[1])))
    n=np.array(list(itertools.product(range(-8,9),repeat=3)))
    n=n[(np.linalg.norm(n,axis=1)>=4)&(np.linalg.norm(n,axis=1)<=8)]
    q=n*dk
    w=c[0]*np.linalg.norm(2*np.sin(q/2),axis=1)
    detune=band(kbox,m)[0]-band(kbox-q,m)[0]-w
    i=int(np.argmin(abs(detune)))
    duration=P["observation_time"]
    site_detunings=[band(kbox+dk*np.array(s),m)[0]-band(kbox+dk*np.array(s)-q[i],m)[0]-w[i]
                    for s in itertools.product((-1,0,1),repeat=3)]
    max_packet_detuning=float(np.max(np.abs(site_detunings)))
    finitebox=dict(L=L,k_indices=index.tolist(),mode_indices=n[i].tolist(),
                   packet_minimum_group_speed=min(packet),packet_maximum_group_speed=max(packet),
                   mode_energy=float(w[i]),detuning=float(detune[i]),
                   max_abs_detuning_packet=max_packet_detuning,
                   remaining_frequency_error_budget=1/duration-max_packet_detuning,
                   projected_squared_current=exact_vertex(kbox,q[i],m))
    return dict(bath_speeds=dict(zip(names,c)),electric_coefficients=dict(zip(names,eps)),
                bands=rows,emitting_heavy=dict(E=float(E),vg=float(speed),cones=cones),
                discrete_reference_box=finitebox, distinct_interband_example=dark_readout(c[2]))


def close(a,b):
    if isinstance(a,dict): return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list): return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-8,rel_tol=2e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    res=run()
    path=ROOT/"results.json"
    if parser.parse_args().check:
        assert close(res,json.loads(path.read_text("utf8"))),"3508 check mismatch"
        print("3508 check passed")
    else:
        path.write_text(json.dumps(res,indent=2)+"\n",encoding="utf8")

