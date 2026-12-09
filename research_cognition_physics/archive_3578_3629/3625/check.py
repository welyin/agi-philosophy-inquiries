"""Lossless two-polarization chain with active internal matter on its bonds."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CIRC = np.array([[1,1],[1j,-1j]])/np.sqrt(2)


def scatter(w,L,s,cfg,hand=None):
    w=np.atleast_1d(w)
    K=cfg["bare_bond_spring"]
    m=cfg["node_mass"]
    gap=cfg["gap"]
    eta=cfg["handedness"] if hand is None else hand
    k=2*np.arcsin(w*np.sqrt(m/K)/2)
    stiff=K-2*cfg["coupling"]**2/(gap+eta*s*w)
    step=np.empty((len(w),2,2))
    step[:,0,0]=1-m*w*w/stiff
    step[:,0,1]=1/stiff
    step[:,1,0]=-m*w*w
    step[:,1,1]=1
    basis=np.ones((len(w),2,2),complex)
    basis[:,1,0]=K*(1-np.exp(-1j*k))
    basis[:,1,1]=basis[:,1,0].conj()
    trans=np.linalg.inv(basis)@np.linalg.matrix_power(step,L)@basis
    t=np.exp(1j*k)/trans[:,1,1]  # outer bond midpoints, separation L+1
    r=-np.exp(1j*k)*trans[:,1,0]/trans[:,1,1]
    np.testing.assert_allclose(abs(t)**2+abs(r)**2,1,rtol=0,atol=4e-12)
    return t,r,k


def rot(phi):
    return np.array([[np.cos(phi),-np.sin(phi)],[np.sin(phi),np.cos(phi)]])


def mono(w,L,cfg):
    t=np.array([scatter(w,L,s,cfg)[0][0] for s in (1,-1)])
    alternate=np.array([scatter(w,L,s,cfg,-cfg["handedness"])[0][0] for s in (1,-1)])
    np.testing.assert_allclose(t,alternate[::-1])
    Jones=(CIRC*t)@CIRC.conj().T
    near,far=map(rot,cfg["endpoint_rotations"])
    offset=cfg["endpoint_time_offset"]*w
    fwd=np.exp(1j*offset)*far.T@Jones@near
    back=np.exp(-1j*offset)*near.T@Jones@far
    product=back@fwd
    # A proper rotation preserves the names of the two lab circular states.
    np.testing.assert_allclose(CIRC.conj().T@product@CIRC,np.diag(t*t),atol=2e-13)
    ref_rat=(t[0]/t[1])**2
    projective=1-abs(np.vdot(fwd,back.T))**2/(np.vdot(fwd,fwd).real*np.vdot(back,back).real)
    expected=1-(2*(t[0].conj()*t[1]).real/np.sum(abs(t)**2))**2
    np.testing.assert_allclose(projective,expected,atol=1e-14)
    return dict(frequency=w,power_transmission=(abs(t)**2).tolist(),
                bidirectional_eigenphase_difference=np.angle(ref_rat),
                absolute_eigenvalue_ratio=abs(ref_rat),reciprocity_null_deficit=projective)


def bulk(w,s,cfg):
    gap,v,eta=cfg["gap"],cfg["coupling"],cfg["handedness"]
    M,K=cfg["node_mass"],cfg["bare_bond_spring"]
    stiffness=K-2*v*v/(gap+s*eta*w)
    k=2*np.arcsin(w*np.sqrt(M/stiffness)/2)
    shift=np.exp(1j*k)-1
    u=np.array([1,1j*s])/np.sqrt(2)
    strain=shift*u
    signature=np.array([1,eta])
    spin=-2*v*strain*signature/(gap+s*eta*w)
    state=np.r_[u,-1j*w*u,spin]
    stress=K*strain+v*spin*signature
    derivative=np.r_[state[2:4],-shift.conjugate()*stress/M,
                     gap*spin[1]+2*v*eta*strain[1],-gap*spin[0]-2*v*strain[0]]
    np.testing.assert_allclose(derivative,-1j*w*state,atol=1e-13)
    energy=np.array([M*w*w/4,K*np.vdot(strain,strain).real/4,
                     gap*np.vdot(spin,spin).real/8,v*np.vdot(strain*signature,spin).real/2])
    flux=stiffness*w*np.sin(k)/2
    stiff_derivative=2*v*v*s*eta/(gap+s*eta*w)**2
    vg=2*stiffness*np.sin(k)/(2*M*w-4*np.sin(k/2)**2*stiff_derivative)
    np.testing.assert_allclose(flux/energy.sum(),vg)
    return dict(k=k,group_velocity=vg,mean_energy_kinetic_elastic_internal_interaction=energy.tolist(),
                mean_flux_at_unit_displacement=flux)


def trap(y,x):
    return np.sum((y[1:]+y[:-1])*np.diff(x)/2)


def pulse(L,s,cfg,count):
    width=cfg["packet_halfwidth"]
    center=cfg["packet_center"]
    w=np.linspace(center-width,center+width,count)
    A=1+np.cos(np.pi*(w-center)/width)
    A/=np.sqrt(trap(A*A,w))
    t,r,k=scatter(w,L,s,cfg)
    d=1e-6
    tp=scatter(w+d,L,s,cfg)[0]
    tm=scatter(w-d,L,s,cfg)[0]
    phase_derivative=np.imag((tp-tm)/(2*d)/t)
    transmitted=trap(A*A*abs(t)**2,w)
    reflected=trap(A*A*abs(r)**2,w)
    centroid=trap(A*A*abs(t)**2*phase_derivative,w)/transmitted
    times=np.arange(cfg["time_gate"][0],cfg["time_gate"][1]+cfg["time_step"]/2,cfg["time_step"])
    K=cfg["bare_bond_spring"]
    displacement=A*t/np.sqrt(K*w*np.sin(k)/2)
    dw=w[1]-w[0]
    modes=np.exp(-1j*np.outer(times,w))*dw/np.sqrt(2*np.pi)
    velocity=modes@(-1j*w*np.cos(k/2)*displacement)
    extension=modes@(2j*np.sin(k/2)*displacement)
    flux=-K*np.real(velocity.conj()*extension)/2
    return dict(energy_transmitted=transmitted,energy_reflected=reflected,
                energy_centroid=centroid,energy_in_gate=trap(flux,times))


def signed_loop(cfg):
    # Determine eta from a finite local measurement, using no chain data.
    d,v,eta=cfg["gap"],cfg["coupling"],cfg["handedness"]
    side=.024
    states=[]
    for x,y in ((-1,-1),(1,-1),(1,1),(-1,1)):
        f=v*side*(x+1j*eta*y)/2
        _,ev=np.linalg.eigh([[0,f.conjugate()],[f,d]])
        states.append(ev[:,0])
    phase=np.angle(np.prod([np.vdot(states[i],states[(i+1)%4]) for i in range(4)]))
    assert np.sign(phase)==eta
    return dict(side=side,loop_phase=phase,curvature_from_loop=phase/side**2)


def compute(cfg):
    gap=cfg["gap"]
    K=cfg["bare_bond_spring"]
    v=cfg["coupling"]
    mass=cfg["node_mass"]
    static=K-2*v*v/gap
    assert static>0
    count=cfg["frequency_samples"]
    rows=[]
    for L in cfg["segment_bonds"]:
        mono_rows=[mono(w,L,cfg) for w in cfg["probe_frequencies"]]
        packet=[pulse(L,s,cfg,count) for s in (1,-1)]
        refined=dict(cfg,time_step=cfg["time_step"]/2)
        finer=[pulse(L,s,refined,2*count-1) for s in (1,-1)]
        gate_error=max(abs(a["energy_in_gate"]-b["energy_in_gate"]) for a,b in zip(packet,finer))
        assert gate_error<1e-5
        for a,b in zip(packet,finer):
            np.testing.assert_allclose(a["energy_centroid"],b["energy_centroid"],atol=2e-7)
        rows.append(dict(bonds=L,monochromatic=mono_rows,packet_plus_minus=finer,
                         relative_energy_centroid=finer[1]["energy_centroid"]-finer[0]["energy_centroid"],
                         gate_step_doubling_change=gate_error))
    return dict(local_material=signed_loop(cfg),static_spring=static,long_wave_speed=np.sqrt(static/mass),
                microscopic_bulk_plus_minus=[bulk(cfg["packet_center"],s,cfg) for s in (1,-1)],
                setup=rows)


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    elif isinstance(a,list) and a and isinstance(a[0],dict):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            compare(x,y)
    else:
        np.testing.assert_allclose(a,b,rtol=7e-8,atol=2e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    data=compute(json.loads((HERE/"inputs.json").read_bytes()))
    path=HERE/"results.json"
    if parser.parse_args().check:
        compare(data,json.loads(path.read_bytes()))
        print("3625 OK")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
