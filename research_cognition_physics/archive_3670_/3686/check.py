"""Analytic phase-space certificate and independent finite-point matrix sanity checks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def matrices():
    x=np.array([[0,1],[1,0]])
    y=np.array([[0,-1j],[1j,0]])
    z=np.diag([1,-1])
    def product(ops):
        result=np.eye(1)
        for op in ops:
            result=np.kron(result,op)
        return result
    return np.array([product([z]*j+[a]+[np.eye(2)]*(2-j))
                     for a in (x,y) for j in range(3)] + [product([z]*3)])


G=matrices()


def coefficients(v,b,m):
    return np.r_[b*np.sin(v/b),2*b*np.sin(v/(2*b))**2,m]


def exact_shell(axis,phi,share,k,b,m,radial):
    n=axis/np.linalg.norm(axis)
    u=np.cross(n,np.eye(3)[np.argmin(abs(n))])
    u/=np.linalg.norm(u)
    v=np.cross(n,u)
    perp=np.cos(phi)*u+np.sin(phi)*v
    q=k*n
    def momenta(r):
        return share*q+r*perp,(share-1)*q+r*perp
    def energies(r):
        return sum(np.linalg.norm(coefficients(p,b,m)) for p in momenta(r))
    low,high=radial
    assert energies(low)<k<energies(high)
    for _ in range(52):
        r=(low+high)/2
        if energies(r)>k:
            high=r
        else:
            low=r
    p,l=momenta(r)
    c,d=coefficients(p,b,m),coefficients(l,b,m)
    a,h=c/np.linalg.norm(c),d/np.linalg.norm(d)
    mid=(p+l)/(2*b)
    jac=np.dot(perp,b*np.sin(p/b)/np.linalg.norm(c)+b*np.sin(l/b)/np.linalg.norm(d))
    projp=(np.eye(8)+np.einsum('i,ijk->jk',a,G))/2
    projm=(np.eye(8)-np.einsum('i,ijk->jk',h,G))/2
    strengths=[]
    for e in (u,v):
        factor=e*np.sinc(q/(2*np.pi*b))
        symbol=np.r_[factor*np.cos(mid),factor*np.sin(mid),0.]
        V=np.einsum('i,ijk->jk',symbol,G)
        trace=np.linalg.norm(projp@V@projm)**2
        ehat=symbol/np.linalg.norm(symbol)
        geometric=(symbol@symbol)*np.linalg.norm(a+h-2*np.dot(h,ehat)*ehat)**2
        assert math.isclose(trace,geometric,rel_tol=1.e-8)
        strengths.append(trace)
    return r,jac,min(strengths)


def calculate():
    cfg=read(HERE/"inputs.json")
    m=read(HERE/cfg["matter"])["reference_electron_mass_MeV"]
    alpha=read(HERE/cfg["charge"])["fine_structure"]
    klo,khi=cfg["energy_MeV"]
    bmin,bmax=cfg["B_MeV"]
    lo,hi=cfg["longitudinal_fraction"]
    rlo,rhi=cfg["transverse_bracket_MeV"]
    pmin=lo*klo
    pmax=math.hypot(hi*khi,rhi)
    dmin=pmin**4/(36*bmax**2)*(1-pmax**2/(30*bmin**2))
    dmax=pmax**4/(12*bmin**2)
    assert dmin>m*m+rlo*rlo and dmax<m*m+rhi*rhi
    gradient_error=pmax**3/(6*bmin**2)
    jac_min=2*(rlo-gradient_error)/math.hypot(pmax,m)
    jac_max=2*(rhi+gradient_error)/math.sqrt(pmin**2-dmax)
    spin_min=16*m*m/khi**2*np.sinc(khi/(2*np.pi*bmin))**2
    width=alpha*(hi-lo)*rlo/jac_max*spin_min
    length=cfg["hbar_c_MeV_m"]/width
    tau=cfg["test_path_m"]/length
    max_flux=cfg["incident_source_power_budget_W"]/(klo*1.e6*cfg["electron_volt_J"])
    single=cfg["apparatus"]["minimum_primary_retained_flux_per_s_for_test"]
    ratio=math.log(max_flux/single)/tau
    min_kinematic_margin=(dmin-m*m-rlo*rlo)/(2*pmax)
    tests=[]
    for i,axis in enumerate([[1.,0,0],[1.,1,0],[1.,1,1],[1.,2,-3.],[-.121,.21,.882]]):
        for phi in (.1,1.41):
            for k,b,t in ((klo,bmax,lo),(khi,bmin,hi),(8650,873000,.503)):
                tests.append(exact_shell(np.array(axis),phi,t,k,b,m,[rlo,rhi]))
    arr=np.array(tests)
    assert (arr[:,2].min()>=spin_min and arr[:,1].min()>=jac_min and arr[:,1].max()<=jac_max)
    return {
        "uniform": {"small_r_deficit_each_squared_MeV2":dmin-m*m-rlo*rlo,
                    "large_r_excess_each_squared_MeV2":m*m+rhi*rhi-dmax,
                    "inner_bracket_energy_deficit_lower_single_MeV":min_kinematic_margin,
                    "radial_derivative_lower":jac_min,"radial_derivative_upper":jac_max,
                    "spin_trace_lower":float(spin_min),"photon_width_lower_MeV":float(width),
                    "mean_path_upper_m":float(length),"optical_depth_lower_1m":float(tau),
                    "log10_no_pair_probability_upper_1m":float(-tau/math.log(10)),
                    "max_input_photons_per_s_by_power":max_flux,
                    "minimum_width_fraction_excluding_one_primary_per_s":float(ratio)},
        "on_shell_cross_checks":{"cases":len(tests),"radius_minmax_MeV":[min(arr[:,0]),max(arr[:,0])],
                                 "minimum_spin_trace":min(arr[:,2]),"largest_radial_derivative":max(arr[:,1])}
    }


def validate(v,w):
    if isinstance(v,dict):
        assert v.keys()==w.keys()
        for k in v:
            validate(v[k],w[k])
    else:
        np.testing.assert_allclose(v,w,rtol=1.e-8,atol=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    if args.check:
        validate(result,read(HERE/"results.json"))
        print("3686 shell, photon width and finite-flight comparison passed")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
