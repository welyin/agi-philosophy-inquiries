"""Finite two-loop vacuum matching and separate metric contact/stress insertions."""
import argparse
import json
from math import pi, exp, sqrt, isclose
from pathlib import Path
import numpy as np


HERE = Path(__file__).resolve().parent


def unit_gauss(order):
    x,w = np.polynomial.legendre.leggauss(order)
    return (1+x)/2,w/2


def proper_time_integrals(tau,order):
    y,weights=unit_gauss(order)
    times=tau+y/(1-y)
    weights=weights/(1-y)**2
    T=np.sum(weights*np.exp(-times)/times**2)/(4*pi)**2
    a,b=times[:,None],times[None,:]
    ab_w=weights[:,None]*weights[None,:]
    # Analytically continued external invariant p^2=-1 lies below threshold.
    J=np.sum(ab_w*np.exp(-a-b+a*b/(a+b))/(a+b)**2)/(4*pi)**2
    c=times[None,None,:]
    denom=(a*b)[:,:,None]+(a+b)[:,:,None]*c
    S=np.sum((ab_w*np.exp(-a-b))[:,:,None]*(weights*np.exp(-times))/denom**2)/(4*pi)**4
    return float(T),float(J),float(S)


def line_readouts(tau,p2):
    P=1+p2
    jac=1/P+tau
    curvature=2*tau/P+tau*tau
    # -K_g''/K_g and 2(K_g'/K_g)^2, averaged over common O(4) rotation.
    contact=1-jac*p2-curvature*p2*p2/6
    twice=jac*jac*p2*p2/3
    return np.exp(-tau*P)/P,jac,contact,twice


def momentum_stress(tau,order):
    y,w=unit_gauss(order)
    # Compact mapping covers [0,infinity); momenta are not cut off a second time.
    p=y/(1-y)
    dw=w*p**3/(1-y)**2/(8*pi*pi)
    cp,ap,sp,bp=line_readouts(tau,p*p)
    weight=dw*cp
    T=float(np.sum(weight))
    sc1=float(np.sum(weight*sp))
    tw1=float(np.sum(weight*bp))
    # Each nonderivative vertex has (sqrt(g))''/sqrt(g)=-1 for this shear.
    single=[T,-T+sc1,tw1]
    double=[T*T,-T*T+2*T*sc1,2*T*tw1]
    u=p[:,None,None]**2
    v=p[None,:,None]**2
    theta=pi*np.arange(1,order+1)/(order+1)
    z=np.cos(theta)
    angle_weight=2*np.sin(theta)**2/(order+1)
    pq=np.sqrt(u*v)*z
    t2=u+v+2*pq
    ct,at,st,bt=line_readouts(tau,t2)
    sunset_weight=weight[:,None,None]*weight[None,:,None]*angle_weight*ct
    def integrate(x):
        return float(np.sum(sunset_weight*x))
    def rot_cross(dotp,x2,y2):
        return (2/9)*(dotp**2-x2*y2/4)
    aq=ap[None,:,None]
    ap3=ap[:,None,None]
    twice_three_lines=bp[:,None,None]+bp[None,:,None]+bt
    two_distinct=2*(ap3*aq*rot_cross(pq,u,v)
                    +ap3*at*rot_cross(u+pq,u,t2)
                    +aq*at*rot_cross(v+pq,v,t2))
    sunset=[integrate(1),integrate(-2+sp[:,None,None]+sp[None,:,None]+st),
            integrate(twice_three_lines+two_distinct)]
    return [np.asarray(a) for a in (single,double,sunset)]


def metric_at(mode,s):
    if mode=="shear":
        return np.diag([1+s,1-s,1,1])
    if mode=="dilation":
        return (1+s)*np.eye(4)
    return np.diag([exp(2*s),exp(-2*s),1,1])


def graph_metric_ratio(g,L,V,I):
    # Representative positive Schwinger matrix. The ratio is identical pointwise
    # for every choice of internal proper times, before the proper-time integrals.
    A=np.array([[2.0,.4],[.4,1.7]]) if L==2 else np.array([[1.3]])
    flat=np.kron(A,np.eye(4))
    curved=np.kron(A,np.linalg.inv(g))
    return float(np.linalg.det(g)**((V-I)/2)*sqrt(np.linalg.det(flat)/np.linalg.det(curved)))


def calculate_case(tau,order,conf):
    T,J,S=proper_time_integrals(tau,order)
    tad,bubble,sunset=momentum_stress(tau,order)
    assert isclose(tad[0],T,rel_tol=3e-8) and isclose(sunset[0],S,rel_tol=3e-8)
    # Two real charged species; g3=-2 in the symmetric tensor normalization.
    delta_y=4*J-T
    delta_s=4*J-2*T
    mass_weight=(2*delta_y+delta_s)/2
    diagrams=[bubble,-2*sunset,mass_weight*tad]
    estimates=np.sum(diagrams,axis=0)
    rho,seagull,pair=map(float,estimates)
    assert isclose(rho,-T*T-2*S+6*T*J,rel_tol=1e-7)
    for value,contact,paired in diagrams:
        assert isclose(contact+paired,-value,rel_tol=5e-7,abs_tol=1e-14)
    def strain_value(mode,s):
        metric=metric_at(mode,s)
        comps=[graph_metric_ratio(metric,*topology)*val[0] for val,topology in
               zip(diagrams,[(2,1,2),(2,2,3),(1,1,1)])]
        return float(sum(comps))
    strains={}
    for mode in ("shear","dilation","isochoric"):
        h=conf["finite_difference_step"]
        m,z,p=[strain_value(mode,s) for s in (-h,0,h)]
        strains[mode]={"relative_vacuum_density":[strain_value(mode,s)/rho for s in conf["strain_values"]],
            "first_divided_by_density":(p-m)/(2*h*rho),
            "second_divided_by_density":(p-2*z+m)/(h*h*rho)}
    def entry(row):
        return dict(zip(("density","one_seagull_insertion","two_first_order_insertions"),map(float,row)))
    return {"T":T,"J_pole":J,"sunset_integral_S":S,
            "neutral_linear_counterterm_over_lambda":2*T,
            "unsubtracted_tadpole_bridge":-2*T*T*exp(-tau),
            "mass_counterterms_over_lambda_squared":{"each_charged_real":delta_y,"neutral":delta_s},
            "matched_vacuum_before_cosmological_subtraction":entry(estimates),
            "remaining_vacuum_entry_after_adding_minus_rho":rho-rho,
            "finite_interaction_vacuum_counterterm":-rho,
            "diagrams":{k:entry(d) for k,d in zip(("quartic_double_bubble","cubic_sunset","pole_mass_insertions"),diagrams)},
            "finite_metric_tests":strains}


def calculate(cfg):
    cases={}
    for tau in cfg["cutoff_proper_time"]:
        low,high=[calculate_case(tau,o,cfg) for o in cfg["loop_orders"]]
        err=max(abs(low[k]-high[k]) for k in ("T","J_pole","sunset_integral_S"))
        high["largest_integral_change_between_orders"]=err
        cases[str(tau)]=high
    # In the conformal probe g=exp(2s cos qx) I, int sqrt(g) R = 6 int exp(2phi)(grad phi)^2.
    ex=cfg["nonzero_q_example"]
    return {"order_lambda_squared":cases,"curvature_counterterm_conformal_hessian_per_volume":
            {str(q):6*ex["counterterm_alpha"]*q*q for q in ex["q_over_m"]},
            "curvature_counterterm_transverse_traceless_hessian_per_volume":
            {str(q):-2*ex["counterterm_alpha"]*q*q for q in ex["q_over_m"]}}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return isclose(a,b,rel_tol=3e-7,abs_tol=2e-7 if abs(a)>0.1 else 5e-11)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    config=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    result=calculate(config)
    dest=HERE/"results.json"
    if args.check:
        assert same(result,json.loads(dest.read_text(encoding="utf8")))
    else:
        dest.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("PASS two-loop vacuum matching, on-shell mass shifts, seagulls and finite metric responses")
