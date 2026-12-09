"""Finite number-preserving angular selection and an unclamped quantum release."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def compute():
    ident=np.eye(2)
    x=np.array([[0.,1.],[1.,0.]])
    y=np.array([[0.,-1j],[1j,0.]])
    z=np.diag([1.,-1.])
    def tensor(a,b,c):
        return np.kron(np.kron(a,b),c)
    alpha=[tensor(x,ident,ident),tensor(z,x,ident),tensor(z,z,x),tensor(z,z,z)]
    spectator=tensor(x,y,ident)
    block=(np.eye(8)+spectator)/2
    for term in alpha:
        assert np.max(abs(term@spectator-spectator@term))<1e-14
        assert abs(np.trace(block@term))<1e-14
    assert math.isclose(np.trace(block).real,4)
    lx=548
    mode=93
    k=2*np.pi*mode/lx
    target=4*np.sin(k)**2-3
    center=np.arctan(target)
    amplitude=2*np.sin(k)*np.sqrt(1+target**2)
    mass=(np.sqrt(5)-1)/2
    gap=np.hypot(mass,amplitude)
    curvature=2*amplitude**2/gap
    inertia=1e6
    top=np.arctan(1/3)
    start=center+.023
    # Compare two action times in units of the independently measured inertia.
    times=np.array([0.,.8,np.pi/2])*np.sqrt(inertia/curvature)
    def rotor(n):
        index=np.arange(1,n+1)
        angle=top*index/(n+1)
        sine=np.sqrt(2/(n+1))*np.sin(np.pi*np.outer(index,index)/(n+1))
        kinetic=(sine*(np.pi*index/top)**2/(2*inertia))@sine.T
        hh=np.kron(kinetic,np.eye(4))
        h_local=[]
        for i,t in enumerate(angle):
            small=mass*z+amplitude*np.cos(t-center)*x
            electronic=np.kron(small,ident)+np.kron(ident,small)
            h_local.append(electronic)
            hh[4*i:4*i+4,4*i:4*i+4]+=electronic
        energy,vec=np.linalg.eigh(hh)
        hi=np.asarray(h_local)
        trap_coord=np.repeat(angle,4)
        # Map d<theta>/dt to the mechanical angular current including both ends.
        angular_current=1j*inertia*hh*(trap_coord[None,:]-trap_coord[:,None])
        result={}
        for band,tag in [(0,"energy_lowering_transfer"),(1,"energy_raising_transfer")]:
            _,v0=np.linalg.eigh(mass*z+amplitude*np.cos(start-center)*x)
            spin=np.kron(v0[:,band],v0[:,band])
            width=.012
            initial=np.kron(np.exp(-.25*((angle-start)/width)**2),spin)
            initial/=np.linalg.norm(initial)
            expansion=vec.T@initial
            rows=[]
            for time in times:
                psi=vec@(np.exp(-1j*time*energy)*expansion)
                prob=abs(psi.reshape(n,4))**2
                mean=np.sum(angle[:,None]*prob)
                internal=np.einsum("ia,iab,ib->",psi.reshape(n,4).conj(),hi,psi.reshape(n,4)).real
                nuclear=np.vdot(psi.reshape(n,4),kinetic@psi.reshape(n,4)).real
                rows.append({"time":float(time),"mean_angle":float(mean),
                    "mechanical_angular_current":float(np.vdot(psi,angular_current@psi).real),
                    "kinetic_energy":float(nuclear),"matter_energy":float(internal)})
            assert np.ptp([r["kinetic_energy"]+r["matter_energy"] for r in rows])<1e-12
            result[tag]=rows
        return result
    fine=rotor(144)
    coarse=rotor(100)
    for tag,rows in fine.items():
        for exact,test in zip(rows,coarse[tag]):
            for key in exact:
                tolerance=.003 if key=="mechanical_angular_current" else 3e-7
                assert abs(exact[key]-test[key]) < tolerance, (tag,key,exact[key],test[key])
    return {"box":[lx,8,8],"quasimomentum_index":[mode,0,0],"sites":lx*64,
            "fermions_at_half_filling":lx*128,"mass":mass,"inertia":inertia,
            "s_selected":target,"theta_selected":center,"active_pair_energy_at_center":-2*gap,
            "positive_curvature_at_center":curvature,"initial_center":start,
            "initial_rms_width":.012,"angular_box":[0.,top],"release":fine}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=4e-9,rel_tol=1e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    path=HERE/"independent_results.json"
    result=compute()
    if parser.parse_args().check:
        assert same(result,json.loads(path.read_text(encoding="utf8")))
        print("3414 conserved inventory, quantum rotor release and angular energy verified.")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
