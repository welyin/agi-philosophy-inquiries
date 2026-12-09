"""Original filled carriers exert torque on a lossless one-/three-step hopping mixer."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def data_at(s,grid,par,thermal=True):
    j=par["fixed_spatial_norm"]
    cth=1/math.hypot(1,s)
    sth=s*cth
    k=2*np.pi*np.arange(grid)/grid
    sk,sk3=np.sin(k),np.sin(3*k)
    f=2*j*(cth*sk-sth*sk3)
    fp=2*j*(cth*np.cos(k)-3*sth*np.cos(3*k))
    angle_derivative=-2*j*(sth*sk+cth*sk3)
    f2=f**2
    term=f*angle_derivative
    esq=f2[:,None,None]+f2[None,:,None]+f2[None,None,:]
    angle_numerator=term[:,None,None]+term[None,:,None]+term[None,None,:]
    vy2=fp[None,:,None]**2
    vx2=fp[:,None,None]**2
    e_coeff,m_coeff=0.,0.
    free={str(t):0. for t in par["temperatures"]} if thermal else {}
    force=dict(free)
    for m in [(.5*(math.sqrt(5)+1))*par["internal_bond"],(.5*(math.sqrt(5)-1))*par["internal_bond"]]:
        energy=np.sqrt(m*m+esq)
        weight=1/energy**3
        # Each positive mass occurs at two signed eigenvalues of the four-site chain.
        e_coeff+=2*np.mean(vy2*weight*(1-f2[None,:,None]/energy**2))/8
        m_coeff+=2*np.mean(vy2*vx2*weight*(1-5*f2[:,None,None]*f2[None,:,None]/energy**4))/8
        if thermal:
            for t in par["temperatures"]:
                if t==0:
                    free[str(t)]-=float(np.mean(energy))
                    occupation=1
                else:
                    free[str(t)]-=float(np.mean(energy+2*t*np.log1p(np.exp(-energy/t))))
                    occupation=np.tanh(energy/(2*t))
                force[str(t)]+=float(np.mean(occupation*angle_numerator/energy))
    matter=(2*j*(cth-3*sth))**2
    return {"s":s,"angle":math.atan(s),"matter_v2":matter,"gauge_v2_at_zero_T":m_coeff/e_coeff,
            "kernel_residual":m_coeff-e_coeff*matter,"zero_T_electric":e_coeff,"zero_T_magnetic":m_coeff,
            "free_energy_per_site":free,"torque_per_site":force}


def compute(par):
    rows=[]
    for grid in par["momentum_grid"]:
        lo,hi=0.,1/3
        assert data_at(lo,grid,par,False)["kernel_residual"]<0
        assert data_at(hi,grid,par,False)["kernel_residual"]>0
        for _ in range(33):
            mid=(lo+hi)/2
            if data_at(mid,grid,par,False)["kernel_residual"]>0:
                hi=mid
            else:
                lo=mid
        root=data_at((lo+hi)/2,grid,par)
        base=data_at(0.,grid,par)
        dtheta=2e-5
        angles=[root["angle"]-dtheta,root["angle"]+dtheta]
        two=[data_at(math.tan(v),grid,par) for v in angles]
        rise={k:root["free_energy_per_site"][k]-v for k,v in base["free_energy_per_site"].items()}
        for t in rise:
            derivative=(two[1]["free_energy_per_site"][t]-two[0]["free_energy_per_site"][t])/(2*dtheta)
            assert math.isclose(-derivative,root["torque_per_site"][t],rel_tol=2e-6)
        rows.append({"momentum_grid":grid,"grid_match":root,"increase_in_free_energy_from_zero":rise,
                     "local_change_of_gauge_minus_matter_squared_speed_per_radian":
                     ((two[1]["gauge_v2_at_zero_T"]-two[1]["matter_v2"])-
                      (two[0]["gauge_v2_at_zero_T"]-two[0]["matter_v2"]))/(2*dtheta)})
    return rows


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(x,b[k]) for k,x in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=5e-8,abs_tol=2e-10)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=compute(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    path=HERE/"results.json"
    if args.check:
        assert same(data,json.loads(path.read_text(encoding="utf8")))
        print("3414 speed matching, fixed-amplitude sea torque and thermal work verified.")
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
