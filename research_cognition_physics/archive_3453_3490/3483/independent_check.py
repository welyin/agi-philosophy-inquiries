"""Two spatial smearings, actual staggered ring and marked Fermi-sea particle/hole."""

import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


def evolution(diagonalization,t):
    e,v=diagonalization
    return (v*np.exp(-1j*e*t))@v.conj().T


def run():
    length=64
    x=np.arange(length)
    step=np.roll(np.eye(length), -1, axis=0)
    root=json.loads(Path(__file__).resolve().parents[1].joinpath("../archive_3387_3421/3417","results.json")
                    .read_text(encoding="utf-8"))[-1]["root"]
    a=root["angle"]
    d=root["internal_ratio"]*(math.cos(a)+math.sin(a))
    rail=np.diag(np.full(3,d),1)+np.diag(np.full(3,d),-1)
    mass=np.linalg.eigvalsh(rail)[-2:]
    kinetic=-1j*(math.cos(a)*(step-step.T)
                 -math.sin(a)*(np.linalg.matrix_power(step,3)-np.linalg.matrix_power(step.T,3)))
    f=lambda p: 2*(math.cos(a)*math.sin(p)-math.sin(a)*math.sin(3*p))
    def wave(p):
        return np.exp(1j*x*p)/math.sqrt(length)
    def state(p,m,branch):
        polar=np.array([[f(p),m],[m,-f(p)]])
        spin=np.linalg.eigh(polar)[1][:,branch]
        return spin[0]*wave(p)+spin[1]*wave(p+math.pi)
    outputs=[]
    for index in (1,3):
        q=2*math.pi*index/length
        k=0.
        kf=3*q
        fi=[f(k+j*q) for j in range(4)]
        scalar=(fi[2]-fi[1])*sum(fi)/16
        smear_f,smear_g=np.cos(q*x),np.sin(2*q*x)
        previous=None
        lines=[]
        for m in mass:
            h=kinetic+np.diag(m*(-1.)**x)
            hh=np.linalg.eigh(h)
            sea=hh[1][:,hh[0]<0]
            hf=(smear_f[:,None]+smear_f[None,:])*h/2
            hg=(smear_g[:,None]+smear_g[None,:])*h/2
            bracket=1j*(hf@hg-hg@hf)
            if previous is not None:
                assert np.linalg.norm(previous-bracket,2)<2e-13
            previous=bracket
            assert abs(wave(kf).conj()@bracket@wave(k)-scalar)<2e-14
            lower,upper=state(k,m,0),state(kf,m,1)
            assert np.linalg.norm(h@lower+math.hypot(m,fi[0])*lower)<5e-14
            assert np.linalg.norm(h@upper-math.hypot(m,fi[3])*upper)<5e-14
            spin_overlap=(1-(m*m+fi[0]*fi[3])/(math.hypot(m,fi[0])*math.hypot(m,fi[3])))/2
            response=abs(upper.conj()@bracket@lower)**2
            assert abs(response-scalar**2*spin_overlap)<1e-15
            assert abs(upper.conj()@np.roll(lower,2))<2e-14
            sine_same=np.sin(q*x)
            same=(sine_same[:,None]+sine_same[None,:])*h/2
            reference=1j*(hf@same-same@hf)
            assert np.linalg.norm(h@reference-reference@h,2)<5e-14
            ef,eg=np.linalg.eigh(hf),np.linalg.eigh(hg)
            pulses=[]
            for dt in (.2,.1,.05,.025):
                uf,ug=evolution(ef,dt),evolution(eg,dt)
                w=ug.conj().T@uf.conj().T@ug@uf
                wr=ug@uf@ug.conj().T@uf.conj().T
                occupied=wr@w@sea
                rho=occupied@occupied.conj().T
                pair_cov=abs(upper.conj()@rho@lower)**2
                pp=float((upper.conj()@rho@upper).real)
                ph=float(1-(lower.conj()@rho@lower).real)
                pulses.append({"segment_time":dt,"excess_covariance":float(pair_cov),
                               "upper_occupation":pp,"marked_hole_probability":ph,
                               "joint_particle_and_hole_probability":float(pair_cov+pp*ph),
                               "covariance_over_squared_loop_area":float(pair_cov/(2*dt**2)**2)})
            assert abs(pulses[-1]["covariance_over_squared_loop_area"]/response-1)<.004
            lines.append({"mass":float(m),"negative_to_positive_spinor_overlap_squared":spin_overlap,
                          "pair_coefficient_per_squared_loop_area":float(response),
                          "exact_bracket_pair_amplitude_magnitude":math.sqrt(response),
                          "finite_double_loops":pulses})
        outputs.append({"q_index":index,"q":q,"registered_initial_k":k,"registered_final_k":kf,
                        "scalar_momentum_transfer":scalar,"lines":lines})
    return {"length":length,"units":"hbar=1, original site spacing=1",
            "theta":a,"open_rail_strength":d,"source_shapes":["cos(qz)","sin(2qz)"],
            "probe":"positive particle and negative hole from same retained rail mode; folded transverse momentum zero",
            "examples":outputs}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)):
        return math.isclose(a,b,rel_tol=2.e-8,abs_tol=3.e-13)
    return a==b


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    file=Path(__file__).with_name("independent_results.json")
    result=run()
    if cli.parse_args().check:
        assert same(result,json.loads(file.read_text(encoding="utf-8")))
        print("3483 independent check passed")
    else:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
