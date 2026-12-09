"""Finite-time charge transfer of a periodic Wilson sea and two equal-energy preparations."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SX = np.array([[0,1],[1,0]],complex)
SY = np.array([[0,-1j],[1j,0]])
SZ = np.diag([1.,-1.])
BETA = np.kron(SZ,np.eye(2))
ALPHA = np.array([np.kron(SX,s) for s in (SX,SY,SZ)])
VERTEX = 1j*BETA@ALPHA[1]


def box(m, length):
    # Cubic box with periodic physical momenta including the Gamma point.
    k = np.arange(length//2+1)*(2*np.pi/length)
    p = np.full(len(k), 2/length)
    p[[0,-1]] = 1/length
    weights = p[:,None,None]*p[None,:,None]*p[None,None,:]
    sx,sy,sz = np.sin(k)[:,None,None],np.sin(k)[None,:,None],np.sin(k)[None,None,:]
    cx,cy,cz = np.cos(k)[:,None,None],np.cos(k)[None,:,None],np.cos(k)[None,None,:]
    w = m+3-cx-cy-cz
    energy = np.sqrt(w*w+sx*sx+sy*sy+sz*sz)
    z = (w*cy-sy*sy)/energy**3
    chi = 2*(w*w+sy*sy)/energy**3
    return energy,weights*z,np.sum(weights*chi)


def setups():
    previous = json.loads((HERE.parent/"3496"/"results.json").read_bytes())["samples"]
    endpoint = []
    for m in [.25,.8]:
        record = previous[str(m)]
        delta = record["soft_M"]["1.0"]/(1+m)-record["electric"]
        _,z,chi = box(m,128)
        endpoint.append((delta,z.sum(),chi))
    dl,zl,cl = endpoint[0]
    dh,zh,ch = endpoint[1]
    assert dl!=dh and zh!=zl
    dz = zh-zl
    # Eliminate p with (u_l^2+u_h^2-g^2 dz^2)^2=4 u_l^2 u_h^2, u_i=p-g z_i.
    ul2 = np.polynomial.Polynomial([dl,-dl*cl])
    uh2 = np.polynomial.Polynomial([dh,-dh*ch])
    poly = (ul2+uh2-np.polynomial.Polynomial([0,dz**2]))**2-4*ul2*uh2
    output = []
    for t in poly.roots():
        assert np.isreal(t) and t>0
        for g in (np.sqrt(t),-np.sqrt(t)):
            p = g*zl+(ul2(t)-uh2(t)+t*dz**2)/(2*g*dz)
            if p>0 and min(1-t*cl,1-t*ch)>0:
                assert max(abs((p-g*z)**2-d*(1-t*chit)) for d,z,chit in endpoint)<2e-11
                output.append((g,p))
    assert len(output)==2
    return sorted(output)


def filter_cos(u):
    return np.sinc(u/np.pi)-(np.sinc(u/np.pi+2)+np.sinc(u/np.pi-2))/2


def four_state_transfer(magnitude, direction, duration, m, g, steps):
    # Flip both spin occupations at each of a pair +k,-k. The difference of the
    # one-body density matrices is P+ - P-. All other occupied orbitals cancel.
    charge = 0.
    work = 0.
    dt = duration/steps
    for sign in (-1,1):
        k = np.zeros(3)
        k[direction] = sign*np.pi/2
        h0 = np.einsum("i,ijk->jk",np.sin(k),ALPHA)+BETA*(m+sum(1-np.cos(k)))
        current = -np.cos(k[1])*ALPHA[1]-np.sin(k[1])*BETA
        e0 = np.linalg.norm(h0,ord=2)
        rho = h0/e0
        orig_energy = np.trace(h0@rho).real
        for step in range(steps):
            phase = (step+.5)/steps
            displacement = magnitude*(phase-np.sin(2*np.pi*phase)/(2*np.pi))
            h = h0+g*displacement*VERTEX
            e,v = np.linalg.eigh(h)
            gap = e[:,None]-e[None,:]
            r = v.conj().T@rho@v
            j = v.conj().T@current@v
            integral = dt*np.sinc(gap*dt/(2*np.pi))*np.exp(-.5j*gap*dt)
            charge += np.sum(j.T*r*integral).real
            rho = v@(r*np.exp(-1j*gap*dt))@v.conj().T
        work += np.trace((h0+g*magnitude*VERTEX)@rho).real-orig_energy
    return np.array([charge,work])


def run():
    out = []
    mass = .5
    w = 1+mass
    e = np.hypot(w,1)
    duration = 2.
    amp = .02
    energy,wz,_ = box(mass,32)
    for g,p in setups():
        sea = []
        for time in (2.,8.,32.):
            electric = -g*np.sum(wz*(1-filter_cos(2*energy*time)))
            sea.append(dict(T=time,bond_per_displacement=electric,bond_plus_bare=p+electric))
        tagged = []
        for direction,z in [(1,-1/e**3),(0,w/e**3)]:
            prediction = 4*g*z*(1-filter_cos(2*e*duration))
            coarse = four_state_transfer(amp,direction,duration,mass,g,96)
            fine = four_state_transfer(amp,direction,duration,mass,g,192)
            small = four_state_transfer(amp/2,direction,duration,mass,g,192)
            assert abs(fine[0]/amp-prediction)<.0004
            assert abs(small[0]/(amp/2)-prediction)<.00015
            tagged.append(dict(momentum_axis="y" if direction==1 else "x",
                               linear_charge_per_displacement=prediction,
                               integrated_charge=fine[0],relative_work=fine[1],
                               change_on_doubling=abs(coarse[0]-fine[0])))
        ratio = tagged[0]["integrated_charge"]/tagged[1]["integrated_charge"]
        assert abs(ratio+1/w)<.001
        out.append(dict(g=g,p=p,finite_box=sea,dc_box=p-g*wz.sum(),tagged=tagged,finite_ratio=ratio))
    return dict(mass=mass,periodic_box=32,tagged_input_energy=8*e,tagged_time=duration,
                tagged_displacement=amp,tagged_linear_ratio=-1/w,setups=out)


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    if isinstance(x,str):
        return x==y
    return math.isclose(x,y,abs_tol=2e-10,rel_tol=1e-8)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    output = run()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert close(output,json.loads(path.read_bytes()))
        print("3501 independent OK: two endpoint roots, finite-time sea and coherent signed transfers")
    else:
        path.write_text(json.dumps(output,indent=2)+"\n",encoding="utf8")
