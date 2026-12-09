"""Two scale-generating thresholds and finite-coupling nodal holdouts from one UV theory."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

HERE=Path(__file__).resolve().parent


def bisect(fun,a,b):
    fa,fb=fun(a),fun(b)
    assert fa*fb<0
    for _ in range(54):
        center=(a+b)/2
        fc=fun(center)
        if fc==0:
            return center
        if fc*fa>0:
            a,fa=center,fc
        else:
            b=center
    return (a+b)/2


def branch(x,sign,eps,mu):
    f=(x-3)**2*(x+2)**3
    fp=5*(x-3)*(x+2)**2*(x-1)
    flavor=x**5*(1-(mu/x)**2)**2.5
    flavor_p=5*x**4*(1-(mu/x)**2)**1.5
    return f-sign*eps*flavor, fp-sign*eps*flavor_p


def node(interval,sign,eps,mu):
    xr=bisect(lambda x:branch(x,sign,eps,mu)[1],*interval)
    t,err=branch(xr,sign,eps,mu)
    poly=(xr-3)**2*(xr+2)**3-t
    fp=5*(xr-3)*(xr+2)**2*(xr-1)
    assert abs(poly**2-eps**2*(xr*xr-mu*mu)**5)<1e-13
    assert abs(2*poly*fp-10*eps**2*xr*(xr*xr-mu*mu)**4)<1e-10
    assert abs(err)<1e-9
    return {"X":xr,"t":t}


def infer(calibration,limits,mu):
    return bisect(lambda e:node([2.95,3.06],1,e,mu)["t"]-calibration,*limits)


def predicted_nodes(eps,mu):
    return {"A_plus":node([2.95,3.06],1,eps,mu),
            "A_minus":node([2.95,3.06],-1,eps,mu),
            "B_plus_left":node([-2.15,-2],1,eps,mu),
            "B_plus_right":node([-2,-1.85],1,eps,mu)}


def weak_scales(a,eps,mu):
    scales=[]
    for n,center,other_multiplicity in [(2,3,3),(3,-2,2)]:
        lpower=eps**2*((center*a)**2-mu**2)**5/(5*a)**(2*other_multiplicity)
        scales.append(lpower**(1/(2*n)))
    return np.array(scales)


def make(cfg):
    t0=cfg["calibration_t_at_positive_sign_SU2_node"]
    err=cfg["calibration_absolute_box_halfwidth"]
    limits=cfg["epsilon_search_bracket"]
    mu=cfg["alternative_flavor_mass_over_initial_a"]
    a2=cfg["a_ratio"]
    e=infer(t0,limits,0)
    obs=predicted_nodes(e,0)
    bounds=[infer(t0+sgn*err,limits,0) for sgn in [1,-1]]
    endrows=[predicted_nodes(z,0) for z in bounds]
    intervals={label:sorted(r[label]["t"] for r in endrows) for label in obs}
    assert intervals["B_plus_left"][0]>intervals["B_plus_right"][1]
    # Independent polynomial companion-matrix solution; includes the pair off the real scan.
    x=Polynomial([0.,1.])
    p=(x-3)**2*(x+2)**3
    all_roots=[]
    for sign in [1,-1]:
        fpoly=p-sign*e*x**5
        roots=fpoly.deriv().roots()
        for z in roots:
            all_roots.append({"sign":sign,"X_real_imag":[z.real,z.imag],
                              "t_real_imag":[fpoly(z).real,fpoly(z).imag]})
    for lab,point in obs.items():
        s=-1 if lab=="A_minus" else 1
        assert min(abs(complex(*r["X_real_imag"])-point["X"]) for r in all_roots if r["sign"]==s)<1e-9
    scales=weak_scales(1,e,0)
    assert np.allclose(weak_scales(a2,e,0)/scales,a2)
    ratio=25*(2/3)**10
    assert math.isclose(scales[1]**6/scales[0]**4,ratio,rel_tol=1e-12)
    split=obs["B_plus_left"]["t"]-obs["B_plus_right"]["t"]
    leading=(1280/(3*math.sqrt(15)))*e**1.5
    em=infer(t0,limits,mu)
    alt=predicted_nodes(em,mu)
    fixed=weak_scales(a2,em,mu)/weak_scales(1,em,mu)
    # A second, deliberately adjusted UV boundary lets Lambda_2 follow a even with fixed mu.
    # The power of epsilon in Lambda_2 is 1/2.
    e_adjusted=em*(a2/fixed[0])**2
    ratios_adjusted=weak_scales(a2,e_adjusted,mu)/weak_scales(1,em,mu)
    assert abs(ratios_adjusted[0]-a2)<3e-13 and ratios_adjusted[1]>a2
    return {"inferred_epsilon":e,"curve_coefficient_h":e*e,
            "epsilon_box":bounds,"nodes":obs,"node_t_boxes":intervals,
            "complex_nodal_stationary_points":all_roots,
            "weak_holomorphic_scales_L2_L3_at_a1":scales.tolist(),
            "L3_power6_over_L2_power4_a_squared":ratio,
            "B_real_pair_separation":split,"B_pair_leading_separation":leading,
            "scale_test":{"a_ratio":a2,"holomorphic_mass_ratios":(weak_scales(a2,e,0)/scales).tolist(),
                          "fixed_coordinate_physical_s5_interval_ratio":a2**5},
            "fixed_bare_mass_model":{"mu":mu,"matched_epsilon":em,"nodes":alt,
                "fixed_coupling_scale_ratios":fixed.tolist(),
                "adjusted_epsilon_at_final_a":e_adjusted,
                "scale_ratios_with_L2_recalibrated":ratios_adjusted.tolist(),
                "initial_L2_L3_dlog_dloga":[(10*9/(9-mu**2)-6)/4,(10*4/(4-mu**2)-4)/6]}}


def equal(a,b):
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in b)
    if isinstance(b,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=2e-11)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    data=make(cfg)
    out=HERE/"results.json"
    if ap.parse_args().check:
        assert equal(data,json.loads(out.read_text(encoding="utf-8")))
    else:
        out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("PASS: two holomorphic thresholds, one-node fit, discriminant holdouts and bare-mass control")
