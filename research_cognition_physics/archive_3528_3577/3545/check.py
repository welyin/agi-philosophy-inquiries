"""Spin routing, differentiated Yang-Baxter and positions of three finite atomic packets."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_bytes())
I=np.eye(3)     # One down spin in one of three ordered slots
P=[I[[1,0,2]],I[[0,2,1]]]
ket=np.array([1.,-1.,0])/math.sqrt(2)


def compose(k,c,other=False):
    count=len(k)
    u,v=k[:,0]-k[:,1],k[:,1]-k[:,2]
    du=np.array([1.,-1.,0])
    dv=np.array([0.,1.,-1.])
    steps=((0,u,du),(1,u+v,du+dv),(0,v,dv))
    if other:
        steps=((1,v,dv),(0,u+v,du+dv),(1,u,du))
    S=np.broadcast_to(I,(count,3,3)).copy()
    grad=np.zeros((3,count,3,3),complex)
    for idx,x,dx in steps:
        z=x[:,None,None]
        R=-(z*P[idx]+1j*c*I)/(z+1j*c)
        dR=1j*c*(I-P[idx])/(z+1j*c)**2
        grad=R[None,...]@grad+dx[:,None,None,None]*(dR@S)[None,...]
        S=R@S
    return S,grad


def read(k,c):
    S,dS=compose(k,c)
    T,dT=compose(k,c,True)
    assert max(np.max(abs(S-T)),np.max(abs(dS-dT)))<3e-14
    out=S@ket
    grad=dS@ket
    shifts=(1j*np.einsum("bi,abi->ba",out.conj(),grad)).real
    assert np.max(abs(shifts.sum(axis=1)))<1e-11
    return out,shifts


def calculate(order):
    u0=CFG["calibration_relative_wave_number"]
    p=CFG["calibration_swap_probability"]
    c=u0*math.sqrt(1/p-1)
    centers=np.array(CFG["rapidities"])
    width=CFG["packet_half_width"]
    # wave number amplitudes proportional to cos(pi*x/2) on [-1,1].
    x,w=np.polynomial.legendre.leggauss(order)
    weight=w*np.cos(math.pi*x/2)**2
    q=np.array(list(itertools.product(x,repeat=3)))
    weights=np.prod(np.array(list(itertools.product(weight,repeat=3))),axis=1)
    assert abs(sum(weights)-1)<2e-10
    packet=centers+width*q
    out,shifts=read(packet,c)
    ctr,shift0=read(centers[None,:],c)
    rho=np.einsum("i,ij,ik->jk",weights,out,out.conj())
    mean=weights@shifts
    rod=CFG["rod_length"]
    extra=np.array([2*rod,0,-2*rod])
    # Direct phase and overlap derivative, including the scalar excluded-length phase.
    def exit_state(k, length):
        S,_=compose(k,c)
        phase=np.exp(-2j*length*(k[:,0]-k[:,2]))
        return (S@ket)*phase[:,None]
    for j in range(3):
        delta=np.eye(3)[j]*1e-5
        z=1j*np.vdot(exit_state(centers[None,:],rod),
                      (exit_state((centers+delta)[None,:],rod)-
                       exit_state((centers-delta)[None,:],rod))/2e-5)
        assert abs(z-(shift0[0,j]+extra[j]))<3e-9
    # Accidentally treating the previously scattered pair as freshly prepared.
    naive=np.zeros(3)
    for idx,z,dz in [(0,centers[0]-centers[1],[1,-1,0]),
                      (1,centers[0]-centers[2],[1,0,-1]),
                      (0,centers[1]-centers[2],[0,1,-1])]:
        sing=float(ket@((I-P[idx])/2)@ket)
        naive-=np.array(dz)*2*c*sing/(c*c+z*z)
    return {"calibrated_c":c,"down_slot_center_probabilities":abs(ctr[0])**2,
            "down_slot_packet_probabilities":np.diag(rho).real,
            "packet_spin_purity":np.trace(rho@rho).real,
            "point_shifts_center":shift0[0],"point_shifts_packet":mean,
            "rods_shifts_packet":mean+extra,"fully_polarized_rod_shifts":extra,
            "unupdated_spin_shifts_center":naive}


def simple(x):
    if isinstance(x,dict):
        return {k:simple(v) for k,v in x.items()}
    if isinstance(x,np.ndarray):
        return x.tolist()
    return float(x)


if __name__=="__main__":
    opts=argparse.ArgumentParser()
    opts.add_argument("--check",action="store_true")
    p=HERE/"results.json"
    minor,major=(simple(calculate(i)) for i in CFG["quadrature_orders"])
    assert all(np.allclose(minor[k],major[k],atol=1e-9,rtol=3e-9) for k in major)
    if opts.parse_args().check:
        old=json.loads(p.read_bytes())
        assert major.keys()==old.keys() and all(np.allclose(major[k],old[k],rtol=1e-8,atol=1e-11) for k in major)
        print("3545 spin gates, finite packets, factorized spatial shifts and rod baseline verified")
    else:
        p.write_text(json.dumps(major,indent=2)+"\n",encoding="utf8")
