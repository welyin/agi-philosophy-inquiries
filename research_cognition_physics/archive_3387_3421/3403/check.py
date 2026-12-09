"""Geometry, canonical source strength, and periodic finite-q sample budgets."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import runpy

import numpy as np

HERE=Path(__file__).resolve().parent
CFG=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
SCALED_BESSELS=runpy.run_path(str(HERE/CFG["bessels"]))["scaled_bessels"]


def ray_table(a,degree):
    nodes, weights=np.polynomial.legendre.leggauss(degree)
    ends=np.array([0.,1.]+[2.**i for i in range(1,55)])
    widths=np.diff(ends)[:,None]
    v=(ends[:-1,None]+widths*(1+nodes)/2).ravel()
    base=(widths*weights/2).ravel()*v*math.sqrt(math.prod(a))/3
    rs=[]
    for k in a:
        i0,i1=SCALED_BESSELS(2*k*v)
        rs.append(i1/i0)
        base*=i0
    z=rs[3]
    return v,base*z*rs[0],base*z*rs[2],base*z*(rs[1]-rs[2])


def point(delta,tab):
    v,wt,wy,wd=tab
    weight=np.exp(-delta/(1-delta)*v)
    t,y,d=(float(np.sum(weight*f)) for f in (wt,wy,wd))
    return d/y,t,y,d


def inverse(eps,tab):
    lo,hi=-28.,-0.0001
    for _ in range(65):
        mid=(lo+hi)/2
        if point(10.**mid,tab)[0] > eps:
            hi=mid
        else:
            lo=mid
    return 10.**((lo+hi)/2)


def finite_readout(delta,a,eps):
    # Geometric bound on the total error in each bulk coefficient at legal q=2pi/L.
    p=eps*CFG["per_face_systematic_fraction_of_geometry_tolerance"]
    k=(1-delta)*np.array(a)
    rho=CFG["local_wavevector_fraction"]
    sigma=2*math.asinh(math.sqrt(delta/(4*(1-delta))))
    def errors(L):
        u=k[1]*math.pi**2/(delta*L**2)
        dispersion=math.expm1(-2*math.log1p(-3*u)) if 3*u<1 else math.inf
        r=math.exp(-sigma*L)
        alias=64*math.cosh(sigma)**4/delta**4*8*r*(1+r*r)/(1-r)**4 if r<1 else math.inf
        return dispersion,alias
    def good(L):
        return max(errors(L)) <= p/2
    lo,hi=1,2
    while not good(2*hi):
        hi*=2
    while hi>lo+1:
        mid=(lo+hi)//2
        if good(2*mid):
            hi=mid
        else:
            lo=mid
    side=2*hi
    fraction=rho*math.sqrt(delta/k[1])/2
    local=math.ceil(math.pi/math.asin(min(1,fraction)))
    shape,alias=errors(side)
    p0max=4*k[3]*math.cosh(sigma)/delta+16*k[3]**2*math.cosh(sigma)**2/delta**2
    r=math.exp(-sigma*side)
    holonomy=p0max*8*r*(1+r*r)/(1-r)**4/(2*k[2]**2*k[3]**2*(2*math.sin(math.pi/side))**2)
    target=eps*CFG["two_source_change_relative_to_true_geometry"]
    s=target/(2*(1+eps)+target)
    independent=math.ceil(math.log(4/CFG["independent_mode_tail_probability"])/(s-math.log1p(s)))
    return {"L_min_for_declared_local_window":local,"L_sufficient_periodic_cube":side,
            "four_volume_sites":str(side**4),"finite_k_relative_bound":shape,
            "periodic_sum_relative_bound":alias,
            "bounded_two_face_ratio_relative_error":2*p/(1-p),
            "unsubtracted_twist_envelope_relative_to_q2_beta":holonomy,
            "per_channel_statistical_relative_target":s,
            "gaussian_independent_configurations_sufficient":independent,
            "actual_qhat_scaled_to_gap":2*math.sin(math.pi/side)*math.sqrt(k[1]/delta)}


def finite_cube(delta,a,L):
    k=(1-delta)*np.array(a)
    q=2*math.pi/L
    nodes=q*np.arange(L)
    x,y,z=np.meshgrid(nodes,nodes,nodes,indexing="ij",sparse=True)
    spatial=delta+2*(k[1]*(1-np.cos(x))+k[2]*(1-np.cos(y))+k[3]*(1-np.cos(z)))
    phase_axes=(x,y)
    ans=[]
    for axis,p in enumerate(phase_axes,1):
        shift=2*k[axis]*(np.cos(p)-np.cos(p+q))
        numerator=8*k[axis]**2*k[3]**2*np.sin(p+q/2)**2*np.sin(z)**2
        value=0.
        for t in nodes:
            d=spatial+2*k[0]*(1-math.cos(t))
            value+=float(np.sum(numerator/(d*(d+shift))**2))
        ans.append(value/L**4)
    return {"L":L,"legal_q":q,"xz_yz_subtracted_kernels":ans,
            "geometry_defect_finite":ans[0]/ans[1]/(a[1]/a[2])-1}


def calculate(degree):
    w=CFG["relative_hopping_integers"]
    a=np.array(w)/(2*sum(w))
    tab=ray_table(a,degree)
    dstar=float(np.sum(tab[3]))
    coefficient=1/(48*math.pi**2)
    rows=[]
    for eps in CFG["geometry_tolerances"]:
        delta=inverse(eps,tab)
        actual,bt,by,d=point(delta,tab)
        mass=2*math.asinh(math.sqrt(delta/(4*(1-delta)*a[0])))
        rows.append({"tolerance":eps,"max_delta":delta,"m":mass,"two_particle_threshold_lower":2*mass,
                     "b_tz":bt,"b_yz":by,"normalized_difference":d,"N_times_g_squared_max":1/bt,
                     "upper_bound_linear_in_epsilon":actual/d,
                     "max_N_by_vertex_threshold":{str(g):math.floor(1/(g*bt)) for g in CFG["unit_squared_vertex_thresholds"]},
                     **finite_readout(delta,a,eps)})
    cfg=CFG["finite_crosscheck"]
    sample=[finite_cube(cfg["delta"],a,n) for n in cfg["sides"]]
    return {"critical_difference":dstar, "epsilon_times_log_asymptote":dstar/coefficient,
            "N_g_squared_over_epsilon_limit":1/dstar,
            "tolerances":rows,"finite_cube_check_delta":cfg["delta"],
            "finite_cube_bulk_defect":point(cfg["delta"],tab)[0],"finite_cube_checks":sample}


def certificate():
    area=runpy.run_path(str(HERE.parent/"3402"/"independent_check.py"))
    w=CFG["relative_hopping_integers"]
    a=[Fraction(x,2*sum(w)) for x in w]
    opt=CFG["rational_lower_bound_reference"]
    den,degree=opt["hopping_denominator"],opt["max_half_length"]
    beta=area["rational_faces"](w,den,degree)
    tail=area["bounds"](w,den,degree)
    d=beta["xz"]/(a[1]*a[3])-(beta["yz"]+tail)/(a[2]*a[3])
    ratio_lower=beta["xz"]*a[2]/((beta["yz"]+tail)*a[1])-1
    product=math.prod(a)
    scale=10**12
    root_lower=Fraction(math.isqrt((product*scale**2).__floor__()),scale)
    d*=root_lower
    assert d>0 and ratio_lower>Fraction(1,50)
    return {"reference_delta":float(1-Fraction(2*sum(w),den)),
            "geometry_defect_lower_bound":math.floor(ratio_lower*10**6)/10**6,
            "normalized_difference_lower_bound":math.floor(d*10**9)/10**9,
            "constant_N_g2_over_epsilon_upper":math.ceil(1/d)}


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    if isinstance(a,str):
        return a==b
    if isinstance(a,int):
        return a==b
    return math.isclose(a,b,rel_tol=5e-9,abs_tol=2e-14)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    coarse,fine=[calculate(degree) for degree in CFG["quadrature_orders"]]
    assert near(coarse,fine)
    fine["rational_uniform_certificate"]=certificate()
    path=HERE/"results.json"
    if args.check:
        assert near(fine,json.loads(path.read_text(encoding="utf8")))
        print("3403 resource envelope and actual periodic source windows OK")
    else:
        path.write_text(json.dumps(fine,indent=2)+"\n",encoding="utf8")
