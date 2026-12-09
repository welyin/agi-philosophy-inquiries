"""Finite cylindrical bag: variational wall pressure and equal-energy axial supports."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np


OUT=Path(__file__).with_name("independent_results.json")
R=2.


def minimize(beta,radius,n):
    # Piecewise linear fields on s=r/R; each positive term integrated at cell midpoint.
    s=(np.arange(n)+.5)/n
    diff=np.diff(np.eye(n+1),axis=0)[:,1:-1]
    mean=(np.eye(n+1)[:-1]+np.eye(n+1)[1:])[:,1:-1]/2
    gf=s*n
    gp=n/(2*radius**2*s)
    pot=.5*beta*radius**2*s/n
    angle=1/(s*n)
    xf=np.linspace(0,1,n+1)
    f=xf.copy()
    p=1-xf**2
    def terms(a,b):
        u=(a[1:]+a[:-1])/2
        v=(b[1:]+b[:-1])/2
        du=np.diff(a)
        dv=np.diff(b)
        pieces=np.array([gf@(du**2),angle@(u*u*v*v),gp@(dv**2),pot@((1-u*u)**2)])
        return u,v,du,dv,pieces
    def gram(mat,weights):
        return mat.T@(weights[:,None]*mat)
    for iteration in range(16):
        u,v,du,dv,en=terms(f,p)
        grad_f=diff.T@(2*gf*du)+mean.T@(2*angle*u*v*v-4*pot*u*(1-u*u))
        grad_p=diff.T@(2*gp*dv)+mean.T@(2*angle*v*u*u)
        grad=np.r_[grad_f,grad_p]
        norm=max(abs(grad))
        if norm < 1e-9:
            break
        ff=gram(diff,2*gf)+gram(mean,2*angle*v*v+4*pot*(3*u*u-1))
        pp=gram(diff,2*gp)+gram(mean,2*angle*u*u)
        fp=gram(mean,4*angle*u*v)
        step=np.linalg.solve(np.block([[ff,fp],[fp,pp]]),-grad)
        d_f,d_p=np.split(step,2)
        for j in range(16):
            test_f=f.copy()
            test_p=p.copy()
            test_f[1:-1]+=2.**(-j)*d_f
            test_p[1:-1]+=2.**(-j)*d_p
            if terms(test_f,test_p)[-1].sum() <= en.sum()+1e-13:
                f,p=test_f,test_p
                break
        else:
            raise RuntimeError("failed energy descent")
    assert norm<1e-9
    energies=terms(f,p)[-1]
    d_e=(2/radius)*(energies[3]-energies[2])
    fwall=(3*f[-1]-4*f[-2]+f[-3])*n/(2*radius)
    pwall=(3*p[-1]-4*p[-2]+p[-3])*n/(2*radius)
    pressure=fwall**2+.5*(pwall/radius)**2
    return {"energy_per_2pi":float(energies.sum()),"wall_pressure_from_endpoint":float(pressure),
            "wall_pressure_from_virtual_work":float(-d_e/radius),
            "d_energy_per_2pi_dR":float(d_e)}


def compute():
    rows=[]
    for b in (.5,.80928898,1.,2.):
        coarse=minimize(b,R,80)
        fine=minimize(b,R,160)
        eps=2e-4
        minus=minimize(b,R-eps,160)
        plus=minimize(b,R+eps,160)
        d=(plus["energy_per_2pi"]-minus["energy_per_2pi"])/(2*eps)
        assert abs(d-fine["d_energy_per_2pi_dR"])<2e-7
        discrepancy=abs(fine["wall_pressure_from_endpoint"]-fine["wall_pressure_from_virtual_work"])
        assert discrepancy<5e-5 and fine["wall_pressure_from_endpoint"]>0
        p=fine["wall_pressure_from_virtual_work"]
        rows.append({"beta":b,"coarse":coarse,"fine":fine,"centered_energy_derivative":d,
                     "bulk_transverse_active_integral_per_2pi":R*R*p,
                     "wall_hoop_surface_stress":-R*p})
    mu_b_over_2pi=.1
    four_pi_G=.005
    R1,R2=3.,6.
    coeff=four_pi_G*mu_b_over_2pi
    return {"wall_radius":R,"weak_4piG":four_pi_G,"longitudinal_ballast_energy_per_2pi":mu_b_over_2pi,
            "field_results":rows,"outer_clock_radii":[R1,R2],
            "static_masses_minus_axially_tense_equal_energy_ballast":{
                "delta_r_nuprime":coeff,"delta_r_psiprime":-coeff,
                "delta_log_outer_over_inner_static_clock_rate":coeff*math.log(R2/R1),
                "delta_inward_free_radial_acceleration_at_inner_radius":coeff/R1,
                "delta_one_minus_circumference_slope":-coeff}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: compare(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else: assert math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-10)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=compute()
    if cli.parse_args().check:
        compare(data,json.loads(OUT.read_text(encoding="utf-8")))
        print("3444 independent finite-cylinder source and force balance verified")
    else:
        OUT.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
