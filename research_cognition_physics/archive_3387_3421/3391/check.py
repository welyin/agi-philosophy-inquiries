"""Heat, susceptibility and neutral polarizability in distinct gauge ensembles."""
import argparse
import json
from pathlib import Path

import numpy as np


BASE=Path(__file__).resolve().parent


def energies(size,kappa):
    axis=2*np.pi*np.arange(size)/size
    cosines=np.cos(axis)
    value=1/(2*kappa)-cosines[:,None,None]-cosines[None,:,None]-cosines[None,None,:]
    return np.arccosh(value)


def grand(g,beta):
    n=1/np.expm1(beta*g)
    var=n*(1+n)
    return {"u":2*np.mean(g*n),"cv":2*beta**2*np.mean(g*g*var),
            "chi":2*beta*np.mean(var)}


def clock_angles(g,beta,n,angles):
    r=np.exp(-beta*g.flatten())[None,:]
    z=r*np.exp(1j*angles[:,None])
    occ=z/(1-z)
    logz=-2*n*np.log1p(-z).real.sum(axis=1)
    weights=np.exp(logz-logz.max())
    weights/=weights.sum()
    gamma=g.flatten()
    energy=2*n*(occ.real@gamma)
    var=2*n*((occ*(1+occ)).real@(gamma*gamma))
    energy_avg=weights@energy
    cv=beta**2*(weights@var+weights@((energy-energy_avg)**2))/g.size
    return weights,cv,energy_avg/g.size


def neutral_logz(g,beta,n,limit=20):
    # Positive canonical coefficients for the particles, duplicated for antiparticles.
    one=[0.]+[n*np.exp(-j*beta*g).sum() for j in range(1,limit+1)]
    a=[1.]
    for m in range(1,limit+1):
        a.append(sum(one[j]*a[m-j] for j in range(1,m+1))/m)
    return np.log1p(sum(v*v for v in a[1:]))


def kernel(size,nt,kappa,theta,shift=1):
    spatial=2*np.pi*np.arange(size)/size
    kx,ky,kz=np.meshgrid(spatial,spatial,spatial,indexing="ij",sparse=True)
    cxyz=np.cos(kx)+np.cos(ky)+np.cos(kz)
    p0=(2*np.pi*np.arange(nt)+theta)/nt
    c,s=np.cos(p0)[:,None,None,None],np.sin(p0)[:,None,None,None]
    inv=1/(1-2*kappa*(c+cxyz))
    return np.mean(2*kappa*c*inv-(2*kappa*s)**2*inv*np.roll(inv,-shift,axis=1))


def finite_source(size,nt,kappa,angles,n,weights,amp,uniform=False):
    # Exact periodic x-line determinant at real bias, without expanding in amp.
    x=2*np.pi*np.arange(size)/size
    cs=np.cos(x)
    profile=np.ones(size) if uniform else cs
    transverse=(cs[:,None]+cs[None,:]).ravel()
    p0=(angles[:,None]+2*np.pi*np.arange(nt))/nt
    shift=np.roll(np.eye(size),1,axis=0)
    wire=np.eye(size)-kappa*(shift+shift.T)
    def logs(bias):
        diag=-2*kappa*(transverse[None,None,:,None]
                      +np.cos(p0[:,:,None,None]-1j*bias*profile))
        matrix=wire+np.eye(size)*diag[...,None,:]
        sign,logabs=np.linalg.slogdet(matrix)
        return (logabs+1j*np.angle(sign)).sum(axis=(1,2))
    change=-n*(logs(amp)-logs(0.))
    norm=nt*size**3*amp**2*np.mean(profile**2)
    fixed=2*change[0].real/norm
    # Re(theta) opposite signs cancel exactly in the projection.
    ratio=weights@np.expm1(change)
    assert abs(ratio.imag)<2e-12
    projected=2*np.log1p(ratio.real)/norm
    return [fixed,projected]


def axial_screening(size,nt,kappa,chi):
    # Infinite x direction; in y,z use periodic trapezoids. Matsubara p0 is discrete.
    axis=2*np.pi*np.arange(size)/size
    t=2*np.pi*np.arange(nt)/nt
    cos_perp=np.cos(axis)[:,None]+np.cos(axis)[None,:]
    active=np.abs(np.sin(t))>1e-12
    t=t[active]
    alpha=np.arccosh(1/(2*kappa)-np.cos(t)[:,None,None]-cos_perp)
    a=np.cosh(2*alpha)-1
    w=(np.sin(t)[:,None,None]**2*np.sinh(2*alpha)/np.sinh(alpha)**2)/(nt*size**2)
    def response(s):
        return chi+np.sum(w/a*s/(a+s))
    native_q=2*np.pi/size
    assert abs(response(1-np.cos(native_q))-kernel(size,nt,kappa,0))<4e-10
    lo,hi=0.,a.min()*(1-1e-11)
    assert response(-hi)<0
    for _ in range(70):
        mid=(lo+hi)/2
        if response(-mid)>0:
            lo=mid
        else:
            hi=mid
    length_inverse=np.arccosh(1+(lo+hi)/2)
    gradient=np.sum(w/a**2)/2  # s=1-cos(q)=qhat^2/2
    grid=2*np.pi*np.arange(1024)/1024
    prop=np.array([1/response(1-np.cos(q)) for q in grid])
    green=np.fft.rfft(prop).real/len(prop)
    work=green[:8]-green[1:9]
    return {"inverse_screening_length_from_quadratic_kernel":length_inverse,
            "first_matter_threshold":2*alpha.min(),"electric_gradient_at_T":gradient,
            "lowest_derivative_mass":np.sqrt(chi/gradient),
            "sheet_step_cost_d2_d3_d4_d5":work[2:6].tolist(),
            "sheet_cost_ratio_d3_over_d2":work[3]/work[2],
            "sheet_cost_ratio_d5_over_d4":work[5]/work[4],
            "asymptotic_sheet_cost_ratio":np.exp(-length_inverse)}


def run(d):
    k=d["kappa"]
    ref=json.loads((BASE/d["precalibrated_zero_T_gauge_stiffness"]).read_text(encoding="utf8"))
    b0=ref["bulk"][-1]["beta_IR"]
    bulk={}
    for size in d["unconstrained_bulk_spatial_grids"]:
        g=energies(size,k)
        rows=[]
        for nt in d["integer_inverse_temperatures"]:
            z=grand(g,nt)
            rows.append({"inverse_T":nt,**z,"energy_per_stiffness":z["u"]/b0,
                         "cv_per_stiffness":z["cv"]/b0,"chi_per_stiffness":z["chi"]/b0,
                         "formal_mass_if_vacuum_gradient_is_kept":np.sqrt(z["chi"]/b0),
                         "weighted_gap_rms":np.sqrt(z["cv"]/(nt*z["chi"])),
                         "conditional_screening":axial_screening(size,nt,k,z["chi"])})
        bulk[str(size)]=rows
    small=d["small_periodic_spatial_box"]
    g=energies(small,k)
    angles=2*np.pi*np.arange(d["global_projection_angles"])/d["global_projection_angles"]
    small_rows=[]
    vacuum=kernel(small,64,k,0)
    assert abs(vacuum-kernel(small,96,k,0))<1e-12
    for nt in d["integer_inverse_temperatures"]:
        z=grand(g,nt)
        assert abs(kernel(small,nt,k,0,0)-z["chi"])<2e-14
        aq=np.array([kernel(small,nt,k,t) for t in angles])
        for n in d["matched_flavors"]:
            weights,cv,u=clock_angles(g,nt,n,angles)
            h=.001
            sec=(neutral_logz(g,nt+h,n)-2*neutral_logz(g,nt,n)+neutral_logz(g,nt-h,n))/h**2
            cv_alt=nt**2*sec/g.size
            assert abs(cv-cv_alt)<2e-6*max(cv,.001)
            row={"Nt":nt,"N":n,"grand_cv":n*z["cv"],"global_Q0_cv":cv,
                 "global_Q0_u":u,"grand_chi":n*z["chi"],"global_Q0_total_chi":0.,
                 "q_x":2*np.pi/small,"vacuum_finite_q":n*vacuum,
                 "grand_finite_q":n*aq[0],"global_Q0_finite_q":n*(weights@aq),
                 "thermal_q_excess_grand":n*(aq[0]-vacuum),
                 "thermal_q_excess_Q0":n*((weights@aq)-vacuum),
                 "global_Q0_cv_per_vacuum_stiffness":cv/(n*b0)}
            if n==2 and nt in (4,6):
                amp=d["finite_source_amplitude"]
                row["finite_real_bias_grand_and_Q0"]=finite_source(small,nt,k,angles,n,weights,amp)
                row["finite_uniform_grand_and_Q0"]=finite_source(small,nt,k,angles,n,weights,amp,True)
                assert abs(row["finite_uniform_grand_and_Q0"][1])<2e-11
                assert np.allclose(row["finite_real_bias_grand_and_Q0"],
                                   [row["grand_finite_q"],row["global_Q0_finite_q"]],
                                   rtol=.004)
            small_rows.append(row)
    best=bulk[str(d["unconstrained_bulk_spatial_grids"][-1])]
    ratios={str(row["inverse_T"]):{"chi_to_Nt4":row["chi"]/best[0]["chi"],
             "cv_to_Nt4":row["cv"]/best[0]["cv"],"cv_to_chi_at_Nt4":row["cv"]/best[0]["chi"],
             "chi_to_cv_at_Nt4":row["chi"]/best[0]["cv"]} for row in best[1:]}
    return {"unit_zero_temperature_stiffness":b0,"mass":g.min(),"bulk_per_flavor":bulk,
            "fixed_background_two_temperature_ratios":ratios,"small_box_ensembles":small_rows}


def compare(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compare(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=2e-12,rtol=2e-8))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    d=json.loads((BASE/"inputs.json").read_text(encoding="utf8"))
    result=run(d)
    path=BASE/"results.json"
    if args.check:
        assert compare(result,json.loads(path.read_text(encoding="utf8")))
        print("3391 heat, finite real bias and charge projection verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
