"""Finite real-space lattice with a dynamical oscillator and signed local preparations."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = {"alpha":.55,"beta":.4,"delta":2.4,"c":.3,"sigma":.45,"bias":.23,
       "mass":2.,"spring_frequency":.85,"coupling":.16,"time":.75,"mixed_fraction":.35}


def f(r):
    return (CFG["bias"]+r[0])*np.exp(-np.sum(r*r,axis=0)/(2*CFG["sigma"]**2))


def model(radius,cap,lam):
    nx=2*radius+1
    r=np.indices((nx,nx,nx)).astype(float)-radius
    center=f(r)
    x=np.array([[0,1],[1,0]],complex)
    z=np.diag([1.,-1.])
    b=CFG["c"]*x+math.sqrt(1-CFG["c"]**2)*z
    gates=(1j*x,1j*b,x@b)
    diag=np.ones((nx,nx,nx,4))
    diag[:,:,:,0]=0
    near=[]
    across=[]
    for j in range(3):
        v=r.copy()
        v[j]-=.5
        high=f(v)
        diag[:,:,:,1+j]=high
        near.append(((1-lam)*(high+center)/2+lam*high)[...,None,None])
        v=r.copy()
        v[j]-=1
        across.append(((1-lam)*(high+f(v))/2+lam*high)[...,None,None])
    def matter(y,shaped):
        out=np.zeros_like(y)
        out[:,:,:,1:]=CFG["delta"]*y[:,:,:,1:]
        if shaped:
            out*=diag[...,None,None]
        for j,u in enumerate(gates):
            n=(*([slice(None)]*3),1+j)
            park=(*([slice(None)]*3),0)
            weight=CFG["alpha"]*(near[j] if shaped else 1.)
            out[n]+=weight*y[park]
            out[park]+=weight*y[n]
            target=[slice(None)]*3
            source=target.copy()
            source[j]=slice(None,-1)
            target[j]=slice(1,None)
            low=(*source,0)
            high=(*target,1+j)
            weight=CFG["beta"]*(across[j][tuple(target)] if shaped else 1.)
            out[high]+=weight*np.einsum("ab,...bn->...an",u,y[low])
            out[low]+=weight*np.einsum("ba,...bn->...an",u.conj(),y[high])
        return out
    omega=CFG["spring_frequency"]
    mass=CFG["mass"]
    ladder=np.diag(np.sqrt(np.arange(1,cap+1)),1)
    coord=(ladder+ladder.T)/math.sqrt(2*mass*omega)
    moment=1j*(ladder.T-ladder)*math.sqrt(mass*omega/2)
    hosc=omega*(np.arange(cap+1)+.5)
    def contributions(y):
        return matter(y,False),y*hosc,CFG["coupling"]*(matter(y,True)@coord.T)
    return gates,matter,moment,contributions


def run_pair(radius,cap,lam,kind,steps):
    gates,matter,momentum,contrib=model(radius,cap,lam)
    nx=2*radius+1
    bound=np.max(abs(np.indices((nx,nx,nx))-radius),axis=0)==radius
    spin=np.array([1,1j])/math.sqrt(2)
    readouts=[]
    for sign in (1,-1):
        y=np.zeros((nx,nx,nx,4,2,cap+1),complex)
        y[radius,radius,radius,0,:,0]=spin/math.sqrt(2)
        dest=[radius]*3
        if kind=="in_x":
            j=0
            target_spin=spin
        else:
            j=1
            dest[j]+=1
            target_spin=gates[j]@spin
        y[(*dest,1+j,slice(None),0)]=sign*target_spin/math.sqrt(2)
        start=[np.vdot(y,p).real for p in contrib(y)]
        force0=-CFG["coupling"]*np.vdot(y,matter(y,True)).real
        for _ in range(steps):
            term=y
            nxt=y.copy()
            for k in range(1,13):
                term=(-1j*CFG["time"]/(steps*k))*sum(contrib(term))
                nxt+=term
            y=nxt
        changes=np.array([np.vdot(y,p).real for p in contrib(y)])-start
        assert abs(changes.sum())<5e-11 and abs(np.vdot(y,y)-1)<1e-11
        readouts.append({"initial_force":float(force0),"final_momentum":float(np.vdot(y,y@momentum.T).real),
                         "energy_changes_matter_spring_contact":changes.tolist(),
                         "outer_cell_probability":float(np.sum(abs(y[bound])**2)),
                         "highest_oscillator_probability":float(np.sum(abs(y[...,-1])**2))})
    plus,minus=readouts
    return {"phase_difference_initial_force":plus["initial_force"]-minus["initial_force"],
            "phase_difference_final_momentum":plus["final_momentum"]-minus["final_momentum"],
            "plus":plus,"minus":minus}


def compute():
    table={}
    for lam in (0.,CFG["mixed_fraction"],1.):
        table[str(lam)]={kind:run_pair(2,4,lam,kind,8) for kind in ("in_x","across_y")}
    unit=CFG["coupling"]
    fc=float(f(np.zeros(3)))
    fx=float(f(np.array([-.5,0,0])))
    fy=float(f(np.array([0,.5,0])))
    def strength(lam,g,end):
        return -2*unit*g*((1-lam)*(fc+end)/2+lam*end)
    for key,row in table.items():
        for label,g,end in (("in_x",CFG["alpha"],fx),("across_y",CFG["beta"],fy)):
            assert abs(row[label]["phase_difference_initial_force"]-strength(float(key),g,end))<1e-12
    low=table["0.0"]["in_x"]["phase_difference_initial_force"]
    high=table["1.0"]["in_x"]["phase_difference_initial_force"]
    mix=table[str(CFG["mixed_fraction"])]
    recovered=(mix["in_x"]["phase_difference_initial_force"]-low)/(high-low)
    enlarged=run_pair(3,6,recovered,"across_y",12)
    convergence=abs(enlarged["phase_difference_final_momentum"]-mix["across_y"]["phase_difference_final_momentum"])
    assert convergence < 2e-7
    return {"parameters":CFG,"f_low_inx_high_acrossy_high":[fc,fx,fy],"phase_pairs":table,
            "recovered_mixture_from_in_x":recovered,"larger_patch_across_y":enlarged,
            "across_y_momentum_change_on_enlargement":convergence}


def clean(x):
    if isinstance(x,dict):
        return {k:clean(v) for k,v in x.items()}
    if isinstance(x,list):
        return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)):
        return round(float(x),10) or 0.
    return x


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=clean(compute())
    path=HERE/"independent_results.json"
    if args.check:
        if data!=json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3372 independent results differ")
        print("3372 independent OK")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
