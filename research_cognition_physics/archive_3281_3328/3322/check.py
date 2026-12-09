"""Self-consistent bound charge and a dynamical common mass scale, including its tail."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,HERE/path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scale_solution(r,u,s,Z,vac):
    # w=r(a-vac): w(0)=0, w constant outside the box (no free imposed force).
    h=r[0]
    k=Z/h**2
    density=(2*u*u+s*s)/r**2
    diag=2*k+density
    diag[-1]-=k
    rhs=2*u**2*s/r**2-r*vac*density
    for j in range(1,len(r)):
        factor=k/diag[j-1]
        diag[j]-=k*factor
        rhs[j]+=factor*rhs[j-1]
    w=np.empty_like(r)
    w[-1]=rhs[-1]/diag[-1]
    for j in range(len(r)-2,-1,-1):
        w[j]=(rhs[j]+k*w[j+1])/diag[j]
    return w


def relax(matter,local,init,q,Z,vac):
    r,u,s,om=init
    w=scale_solution(r,u,s,Z,vac)
    for _ in range(100):
        a=vac+w/r
        u,s,om=local.solve_deformed(matter,(r,u,s,om),q,a)
        new=scale_solution(r,u,s,Z,vac)
        if np.max(np.abs((new-w)/r))<3e-12:
            w=new
            break
        w=new
    else:
        raise RuntimeError("common scale and bound matter did not settle together")
    a=vac+w/r
    h=r[0]
    e_matter=local.energy(r,u,s,om,a)
    e_field=2*math.pi*Z*np.sum(np.diff(np.r_[0.,w])**2)/h
    energy=e_matter+e_field
    D=-w[-1]
    exterior=2*math.pi*Z*D**2/(r[-1]+h)
    flux_charge=4*math.pi*Z*D
    integrated=4*math.pi*h*np.sum(2*u*u*(a-s/r)+s*s*a)
    assert abs(flux_charge/integrated-1)<2e-8
    assert min(a)>0 and 0<exterior<e_field
    return (r,u,s,om),{"bar_Q":q,"Z":Z,"asymptotic_scale":vac,"E":energy,
       "omega":om,"central_a":float(vac+(4*w[0]/r[0]-w[1]/r[1])/3),
       "massive_matter_energy":e_matter,"total_scale_gradient_energy":e_field,
       "exterior_gradient_energy_beyond_box":exterior,"D":D,
       "integrated_source":integrated,"tail_charge":flux_charge,
       "tail_charge_over_E_times_vac":flux_charge*vac/energy}


def compute(cfg):
    matter=load_module("original_matter",cfg["original_matter"])
    local=load_module("mass_update",cfg["fixed_charge_mass_update"])
    records=[]
    for size,n in cfg["meshes"]:
        samples=[]
        for q in cfg["charges"]:
            seed=matter.solve(q,size,n)
            for Z in cfg["kinetic_Z"]:
                state,row=relax(matter,local,seed,q,Z,cfg["vacuum_scale"])
                if (size,n)==tuple(cfg["meshes"][-1]):
                    left,right=cfg["boundary_test"]
                    e1=relax(matter,local,state,q,Z,left)[1]["E"]
                    e2=relax(matter,local,state,q,Z,right)[1]["E"]
                    row["boundary_derivative"]=(e2-e1)/(right-left)
                    assert abs(row["boundary_derivative"]/row["tail_charge"]-1)<1e-6
                samples.append(row)
        records.append({"box":size,"intervals":n,"samples":samples})
    by_Z=[]
    for Z in cfg["kinetic_Z"]:
        a,b=[s for s in records[-1]["samples"] if s["Z"]==Z]
        ratio=b["E"]/a["E"]
        by_Z.append({"Z":Z,"from_total_masses_AB_over_AA":ratio,
                     "from_far_fields_AB_over_AA":b["D"]/a["D"],
                     "from_total_masses_BB_over_AA":ratio**2})
    for prev,last in zip(records[-2]["samples"],records[-1]["samples"]):
        assert abs(prev["E"]/last["E"]-1)<3e-5
        assert abs(last["tail_charge_over_E_times_vac"]-1)<3e-5
        assert last["E"]<last["bar_Q"]*last["asymptotic_scale"]
    return {"mesh_results":records,"two_body_soft_exchange":by_Z}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=4e-7,abs_tol=1e-9)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    data=compute(cfg)
    target=HERE/"results.json"
    if ap.parse_args().check:
        assert same(data,json.loads(target.read_bytes()))
    else:
        target.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("3322 nonlinear matter, mass-scale profile, tail and fixed-charge variation verified")
