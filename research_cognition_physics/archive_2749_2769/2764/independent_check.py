"""Hinge-by-hinge tangent transport and an angular-grid partition, independent of Bessel sums."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
N=4
TEMP=.73
J=1.25


def unit(x):
    return x/np.linalg.norm(x)


def spin(v,axis,angle):
    return v*np.cos(angle)+np.cross(axis,v)*np.sin(angle)+axis*np.dot(axis,v)*(1-np.cos(angle))


def cap(height):
    angles=np.arange(N)*2*np.pi/N
    apex=np.array([0.,0.,height])
    base=np.stack([np.cos(angles),np.sin(angles),np.zeros(N)],axis=1)
    rays=np.array([unit(v-apex) for v in base])
    normals=np.array([unit(np.cross(rays[j],rays[(j+1)%N])) for j in range(N)])
    directions=np.arccos(np.clip(np.sum(rays*np.roll(rays,-1,axis=0),axis=1),-1,1))
    initial=rays[0]
    moved=initial.copy()
    for j in range(N):
        r=rays[(j+1)%N]
        n0,n1=normals[j],normals[(j+1)%N]
        angle=np.arctan2(np.dot(r,np.cross(n0,n1)),n0@n1)
        moved=spin(moved,r,angle)
    holonomy=np.arctan2(normals[0]@np.cross(initial,moved),initial@moved)
    deficit=2*np.pi-directions.sum()
    assert abs(np.sin(holonomy)-np.sin(deficit))<1e-12
    assert abs(np.cos(holonomy)-np.cos(deficit))<1e-12
    return directions,deficit


def transfer_log(angles,m,temp,gauge=None):
    count=48
    phi=np.arange(count)*2*np.pi/count
    deg=len(angles)
    shifts=np.zeros(deg) if gauge is None else np.asarray(gauge)
    transfer=np.eye(count)
    for j,a in enumerate(angles):
        shift=m*a+shifts[j]-shifts[(j+1)%deg]
        local=np.exp(J/temp*np.cos(phi[None,:]-phi[:,None]+shift))/count
        transfer=transfer@local
    return np.log(np.trace(transfer))


def quick_log(height,m,temp):
    a=2*np.arcsin(np.sin(np.pi/N)/np.sqrt(1+height**2))
    phi=2*np.pi*np.arange(64)/64
    ev=np.fft.fft(np.exp(J/temp*np.cos(phi+m*a)))/len(phi)
    return np.log(np.real(np.sum(ev**N)))


def evaluate():
    h0=np.sqrt((np.sin(np.pi/N)/np.sin(3*np.pi/(4*N)))**2-1)
    mvals=[1,2]
    angles,deficit=cap(h0)
    assert abs(deficit-np.pi/2)<1e-12
    gauge=[.37,-.61,1.2,-.24]
    for h in [h0,.2,1.4,2.5]:
        a,_=cap(h)
        for m in mvals:
            assert abs(transfer_log(a,m,TEMP,gauge)-quick_log(h,m,TEMP))<1e-12
    dh=1e-5
    dt=1e-5
    force=lambda h,m,t:t*(quick_log(h+dh,m,t)-quick_log(h-dh,m,t))/(2*dh)
    f=[force(h0,m,TEMP) for m in mvals]
    assert abs(f[0])>.02 and abs(f[1])<2e-9
    # Test reversible heat via dS/dh = df/dT, with the angular registers at equilibrium.
    entropy=lambda h,m:( (TEMP+dt)*quick_log(h,m,TEMP+dt)-(TEMP-dt)*quick_log(h,m,TEMP-dt))/(2*dt)
    heat_slope=(entropy(h0+dh,1)-entropy(h0-dh,1))/(2*dh)
    force_slope=(force(h0,1,TEMP+dt)-force(h0,1,TEMP-dt))/(2*dt)
    assert abs(heat_slope-force_slope)<4e-6
    # Keep the actual two mechanical stops from the declared experiment.
    heights=np.linspace(h0-.15,h0+.15,1601)
    spring=200.
    released=[]
    for m in mvals:
        z=np.exp([quick_log(h,m,TEMP) for h in heights])
        weight=np.exp(-spring*(heights-h0)**2/(2*TEMP))*z
        weight[[0,-1]]*=.5
        weight/=sum(weight)
        a0=np.sin(np.pi/N)
        A=N*a0*np.sqrt(1+heights**2-a0*a0)
        deficit_h=2*np.pi-2*N*np.arcsin(a0/np.sqrt(1+heights**2))
        released.append([float(weight@heights),float(weight@A),float(weight@deficit_h)])
    assert np.linalg.norm(np.diff(released,axis=0))>.001
    return {"round":2764,"ordinary_hinge_rotation_equals_defect_each_of_four_heights":True,
            "height_at_quarter_turn":round(float(h0),9),"registration_free_clamped_forces":np.round(f,8).tolist(),
            "released_means_height_area_total_deficit_m1_m2":np.round(released,8).tolist(),
            "temperature_derivative_of_axial_force":round(float(force_slope),6),
            "arbitrary_local_axis_zero_shifts_leave_partition_invariant":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    dest=HERE/"independent_results.json"
    if args.check:
        assert dest.read_bytes()==raw
    else:
        dest.write_bytes(raw)
    print("2764 independent verified",hashlib.sha256(raw).hexdigest()[:12])
