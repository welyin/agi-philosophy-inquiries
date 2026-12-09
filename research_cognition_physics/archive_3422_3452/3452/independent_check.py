"""Actual finite freely joined nodes, rigid clamps, and inverse-length commands."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
K=1.e-4


def construct():
    verts=np.array(list(itertools.product(range(-2,3),repeat=3)))
    ids={tuple(p):i for i,p in enumerate(verts)}
    v=np.eye(3,dtype=int)
    dirs=list(v)
    for a,b in itertools.combinations(v,2):
        dirs.extend([a+b,a-b])
    pairs=[(i,ids[tuple(x+d)]) for i,x in enumerate(verts) for d in dirs if tuple(x+d) in ids]
    a,b=np.array(pairs).T
    vec=verts[b]-verts[a]
    lens=np.linalg.norm(vec,axis=1)
    units=vec/lens[:,None]
    return verts,a,b,lens,units


def fit(open_nodes, verts, a, b, lens, dirs, rate):
    size=len(verts)
    target=-lens*(rate[a]+rate[b])/2
    free=np.ones((size,1)) if open_nodes else (np.max(abs(verts),axis=1)<2)[:,None]
    def rigidity(u):
        return np.sum((u[b]-u[a])*dirs,axis=1)
    def loads(tension):
        force=dirs*tension[:,None]
        return np.column_stack([np.bincount(b,weights=part,minlength=size)
                                -np.bincount(a,weights=part,minlength=size) for part in force.T])
    u=np.zeros((size,3))
    err=free*loads(target)
    norm=np.vdot(err,err)
    direction=err.copy()
    for _ in range(350):
        if norm<1.e-27:
            break
        delta=rigidity(direction)
        alpha=norm/np.vdot(delta,delta)
        u+=alpha*direction
        err-=alpha*free*loads(delta)
        new_norm=np.vdot(err,err)
        direction=err+new_norm/norm*direction
        norm=new_norm
    residual=rigidity(u)-target
    force=-K*loads(residual)
    assert np.linalg.norm(force*free)<1.e-12 and np.linalg.norm(np.sum(force,axis=0))<1.e-14
    return {"extra_Hessian":K*np.vdot(residual,residual)/np.vdot(rate,rate),
            "stored_spring_energy":.5*K*np.vdot(residual,residual),
            "max_restraining_force_per_node":np.linalg.norm(force,axis=1).max()},u


def compute():
    verts,a,b,lens,dirs=construct()
    x=verts[:,0]
    slope=.01
    rate=slope*x
    trial=-rate[:,None]*verts
    trial[:,0]+=.5*slope*np.sum(verts**2,axis=1)
    target=-lens*(rate[a]+rate[b])/2
    assert np.max(abs(np.sum((trial[b]-trial[a])*dirs,axis=1)-target))<2e-16
    op,u=fit(True,verts,a,b,lens,dirs,rate)
    cl,_=fit(False,verts,a,b,lens,dirs,rate)
    assert op["extra_Hessian"]<1e-23 and cl["stored_spring_energy"]>1e-7
    # Angle from the true three node coordinates; a rigid-body null vector cancels to first order.
    lookup={tuple(p):i for i,p in enumerate(verts)}
    O,A,B=(lookup[key] for key in ((0,0,0),(1,0,0),(0,1,0)))
    assert abs((u[A]-u[O])[1]+(u[B]-u[O])[0]-slope/2)<1e-12
    nonlinear=[]
    for f in (1.,.5,.25):
        pos=verts+f*trial
        actual=np.linalg.norm(pos[b]-pos[a],axis=1)
        mismatch=actual-(lens+f*target)
        v1,v2=pos[A]-pos[O],pos[B]-pos[O]
        angle=math.acos(np.dot(v1,v2)/np.linalg.norm(v1)/np.linalg.norm(v2))
        nonlinear.append({"slope":slope*f,"angle_minus_pi_over_2":angle-math.pi/2,
                          "trial_energy_for_linear_motor_command":.5*K*np.vdot(mismatch,mismatch)})
    rows=[]
    for q in (.4,.2,.1,.05):
        field=np.sin(q*x)/q
        fitq,_=fit(True,verts,a,b,lens,dirs,field)
        rows.append({"q":q,"open_extra_Hessian":fitq["extra_Hessian"],
                     "extra_Hessian_over_kq4":fitq["extra_Hessian"]/(K*q**4)})
    assert 15<rows[-2]["open_extra_Hessian"]/rows[-1]["open_extra_Hessian"]<17
    return {"nodes":len(verts),"bonds":len(lens),"spring":K,"open_affine":op,
            "all_surface_nodes_fixed":cl,"finite_trial":nonlinear,"odd_long_wave":rows}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-7,abs_tol=1e-22)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    result=compute()
    path=HERE/"independent_results.json"
    if args.check:
        assert same(result,json.loads(path.read_text(encoding="utf-8")))
        print("3452 independent OK: open affine zero load, physical angles, clamped and long waves")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
