"""Recover a finite impedance contrast from a signed pulse on an actual loaded chain."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def record(mass, bond, position, velocity, times, station):
    # bond has two clamped end springs as well as the internal ones.
    # Similarity transform to the positive mass-normalized real dynamical matrix.
    d = np.diag((bond[:-1]+bond[1:])/mass)
    off = -bond[1:-1]/np.sqrt(mass[:-1]*mass[1:])
    d += np.diag(off,1) + np.diag(off,-1)
    w2,u = np.linalg.eigh(d)
    w=np.sqrt(w2)
    left=u[station,:]/np.sqrt(mass[station])
    a=left*(u.T@(np.sqrt(mass)*position))
    b=left*(u.T@(np.sqrt(mass)*velocity))/w
    angles=times[:,None]*w[None,:]
    return np.cos(angles)@a+np.sin(angles)@b


def compute(primary):
    eps=primary["displacements"][0]
    gamma=primary["log_speed_slope"]
    beta=primary["log_impedance_slope"]
    cl,cr=np.exp(np.array([-1.,1.])*gamma*eps)
    j=np.arange(-180,211)
    center=-72
    launch_width=8.
    monitor=int(np.where(j==-24)[0][0])
    k0=2*np.arcsin(.97/(2*cl))
    position=np.exp(-.5*((j-center)/launch_width)**2)*np.cos(k0*(j-center))
    wave_numbers=2*np.pi*np.fft.fftfreq(len(j))
    signed_frequency=2*cl*np.sin(wave_numbers/2)
    velocity=np.fft.ifft(-1j*signed_frequency*np.fft.fft(position)).real
    times=np.arange(0,276,.125)
    wlist=[.84,1.10]
    test=[np.exp(1j*w*times) for w in wlist]
    reference=record(np.ones(len(j)),np.full(len(j)+1,cl**2),position,velocity,times,monitor)
    incident=np.array([kernel@reference for kernel in test])
    assert min(abs(incident))>5
    samples=[]
    for beta_s,load in [(beta,0.),(-beta,0.),(0.,.35),(beta,.35),(-beta,.35)]:
        zl,zr=np.exp(np.array([-1.,1.])*beta_s*eps)
        ml,mr=zl/cl,zr/cr
        mass=np.where(j<0,ml,mr)
        mass[j==0]=(ml+mr)/2+load
        bond_left_endpoint=np.arange(j[0]-1,j[-1]+1)
        bond=np.where(bond_left_endpoint<0,zl*cl,zr*cr)
        data=record(mass,bond,position,velocity,times,monitor)
        recovered=[]
        for w,kernel,signal in zip(wlist,test,incident):
            kl,kr=2*np.arcsin(w/(2*cl)),2*np.arcsin(w/(2*cr))
            yl,yr=zl*np.cos(kl/2),zr*np.cos(kr/2)
            ratio=(yr-1j*w*load)/yl
            predicted=(1-ratio)/(1+ratio)
            measured=(kernel@(data-reference))/signal * np.exp(2j*kl*j[monitor])
            admittance=(1-measured)/(1+measured)
            inferred=np.log(admittance.real*np.cos(kl/2)/np.cos(kr/2))/(2*eps)
            inferred_load=-yl*admittance.imag/w
            t=1+predicted
            reflectance=abs(predicted)**2
            transmission=yr/yl*abs(t)**2
            assert abs(reflectance+transmission-1)<2e-14
            assert abs(measured-predicted)<3e-5
            recovered.append({"frequency":w,"theory_r":[predicted.real,predicted.imag],
                              "finite_trace_r":[measured.real,measured.imag],
                              "recovered_beta":inferred,"recovered_junction_mass":inferred_load,
                              "reflected_power_fraction":reflectance,"transmitted_power_fraction":transmission,
                              "junction_mass_force_amplitude_per_incident_displacement":load*w*w*abs(t)})
        samples.append({"true_beta":beta_s,"added_mass":load,"ports":recovered})
    return {"geometry":{"sites":len(j),"first_index":int(j[0]),"last_index":int(j[-1]),
                        "launch_center":center,"launch_width":launch_width,
                        "monitor":int(j[monitor]),"dt":.125,"time_window_end":float(times[-1]),
                        "q_left":-eps,"q_right":eps,"c_left":cl,"c_right":cr},
            "samples":samples}


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    ans=compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path=HERE/"independent_results.json"
    if args.check:
        if not near(ans,json.loads(path.read_text(encoding="utf-8"))):
            raise SystemExit("3628 independent mismatch")
        print("3628 independent OK")
    else:
        path.write_text(json.dumps(ans,indent=2,allow_nan=False)+"\n",encoding="utf-8")
