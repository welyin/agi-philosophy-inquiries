"""Optical sample recovery and transverse clamped force on one periodic circuit."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def strain_samples(v, gamma):
    return 1+gamma*(v-1)*(v-3)*(v-4)


def spectral_weights(size, dev):
    # Link-midpoint phases make the curl a real cross product at fixed k.
    indices=np.indices((size,size,size)).reshape(3,-1).T[1:]
    shell=np.minimum(indices,size-indices)
    v=4*np.sin(np.pi*np.arange(size//2+1)/size)**2
    d=np.sqrt(v[shell])
    curls=np.zeros((len(d),3,3))
    for i,j,k in [(0,1,2),(1,2,0),(2,0,1)]:
        curls[:,i,j]=-d[:,k]
        curls[:,j,i]=d[:,k]
    lam=dev["lambda"]
    f0=dev["f0_Hz"]
    K=curls.transpose(0,2,1)@((1+lam*v[shell])[:,:,None]*curls)
    eig,vec=np.linalg.eigh(K)
    assert abs(eig[:,0]).max()<2e-13
    poles=np.sqrt(eig[:,1:])
    freq=f0*poles
    face_field=np.square(curls@vec[:,:,1:])
    h=dev["Planck_Js"]
    kB=dev["Boltzmann_J_per_K"]
    cold,hot=dev["temperatures_K"]
    dn=1/np.expm1(h*freq/(kB*hot))-1/np.expm1(h*freq/(kB*cold))
    slopes=f0*lam*v[shell][:,:,None]*face_field/poles[:,None,:]
    weighted=-1e18*h/dev["length_unit_m"]*(slopes*dn[:,None,:]).sum(axis=2)
    weights=np.bincount(shell.ravel(),weights=weighted.ravel(),minlength=len(v))
    # Three out-of-plane Nyquist modes are removed from the thermal bath.
    f_cargo=f0*math.sqrt(8*(1+4*lam))
    n_cargo=1/math.expm1(h*f_cargo/(kB*hot))-1/math.expm1(h*f_cargo/(kB*cold))
    df_cargo=f_cargo*4*lam/(1+4*lam)
    weights[-1]+=3e18*h/dev["length_unit_m"]*n_cargo*df_cargo
    return v[1:], weights[1:], float(h*((freq*dn).sum()-3*f_cargo*n_cargo))


def optical(v,g,dev):
    x=dev["symmetric_displacement_m"]/dev["length_unit_m"]
    f0=dev["f0_Hz"]
    lam=dev["lambda"]
    fm,fp=(f0*math.sqrt(2*v*(1+lam*v*(1+sign*x*g)**2)) for sign in [-1,1])
    tol=dev["frequency_halfwidth_Hz"]
    denom=8*x*f0*f0*lam*v*v
    return (fp-fm, ((fp-tol)**2-(fm+tol)**2)/denom,
            ((fp+tol)**2-(fm-tol)**2)/denom)


def calculate():
    cfg=read(HERE/"inputs.json")
    dev=read(HERE/cfg["instrument"])
    src=read(HERE/cfg["source"])
    old,old_w,_=spectral_weights(cfg["old_size"],dev)
    v,weights,heat=spectral_weights(cfg["new_size"],dev)
    assert np.allclose(v[1::2],old) and np.all(weights<0)
    lam=dev["lambda"]
    t0=1/(4*src["swap_rate_Hz"])
    tau=src["common_population_lifetime_s"]
    length=src["force_gate_after_swap_s"]/tau
    survival=math.exp(-t0/tau)*(-math.expm1(-length))/length
    f_cargo=dev["f0_Hz"]*math.sqrt(8*(1+4*lam))
    single_force=-1e18*dev["Planck_Js"]*f_cargo*4*lam/(1+4*lam)*survival/dev["length_unit_m"]
    force_err=dev["force_difference_halfwidth_N"]*1e18
    selected=cfg["new_optical_holdout_harmonic"]-1
    rows=[]
    for gamma in (0.,1.):
        gs=strain_samples(v,gamma)
        assert np.max(abs(strain_samples(old,gamma)-1))<2e-14
        limits=[optical(s,g,dev)[1:] for s,g in zip(v,gs)]
        limits[-1]=(1-force_err/abs(single_force),1+force_err/abs(single_force))
        force=weights@gs
        lo=sum(w*b for w,(a,b) in zip(weights,limits))-force_err
        hi=sum(w*a for w,(a,b) in zip(weights,limits))+force_err
        assert lo<force<hi
        rows.append({"gamma":gamma,"old_427_force_aN":old_w@strain_samples(old,gamma),
                     "new_j3_plus_minus_frequency_difference_Hz":optical(v[selected],gs[selected],dev)[0],
                     "new_3451_force_aN":force,"full_calibration_read_interval_aN":[lo,hi]})
    # Even if a force difference is small, classification by frequency is independent.
    assert abs(rows[0]["new_j3_plus_minus_frequency_difference_Hz"]-
               rows[1]["new_j3_plus_minus_frequency_difference_Hz"])>4*dev["frequency_halfwidth_Hz"]
    return {"nonzero_axis_samples":v.tolist(),"force_weights_aN":weights.tolist(),
            "thermal_mode_count":2*(cfg["new_size"]**3-1)-3,
            "clamped_thermal_energy_difference_J":heat,"averaged_unit_cargo_force_aN":single_force,
            "rows":rows}


def compare(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            compare(x[k],y[k])
    elif isinstance(x,list) and x and isinstance(x[0],dict):
        assert len(x)==len(y)
        for a,b in zip(x,y):
            compare(a,b)
    else:
        np.testing.assert_allclose(x,y,rtol=2e-10,atol=0.)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    if parser.parse_args().check:
        compare(result,read(HERE/"results.json"))
        print("3699 shared specimen, calibration shells, held-out force and gap verified")
    else:
        print(json.dumps(result,indent=2))
