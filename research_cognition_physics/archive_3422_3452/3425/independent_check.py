"""Matched radial clocks, forces and echo; two angular geometries and a fixed-endpoint ray."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
MU=.02
R=12.
B_FLAT=3.5
SEPARATION=2*math.acos(B_FLAT/R)


def lapse(r,mu):
    return 1-mu/r


def bump(r):
    return np.maximum(1-((r-4)/2)**2,0.)**3


def ray(eta,mu,n):
    nodes,weights=np.polynomial.legendre.leggauss(n)
    def legs(rt):
        St=rt*(1+eta*bump(rt))
        Nt=lapse(rt,mu)
        b=St/Nt
        angle=coordinate_length=first_derivative=0.
        breaks=[rt]+[p for p in [2.,6.] if rt<p<R]+[R]
        for left,right in zip(breaks,breaks[1:]):
            low,high=math.sqrt(left-rt),math.sqrt(right-rt)
            u=(low+high)/2+nodes*(high-low)/2
            r=rt+u*u
            N=lapse(r,mu)
            S=r*(1+eta*bump(r))
            log_ratio=np.log1p(u*u/rt)+np.log1p(eta*(bump(r)-bump(rt))/(1+eta*bump(rt)))
            log_ratio-=np.log1p(mu*u*u/(r*rt*Nt))
            sine=np.exp(-log_ratio)
            root=np.sqrt(-np.expm1(-2*log_ratio))
            measure=weights*(high-low)*u/root
            angle+=np.sum(measure*sine/S)
            coordinate_length+=np.sum(measure/N)
            first_derivative+=np.sum(measure*sine**2*bump(r)/(N*(1+eta*bump(r))))
        return 2*angle,4*lapse(R,mu)*coordinate_length,b,4*lapse(R,mu)*first_derivative
    lo,hi=2.4,4.8
    assert legs(lo)[0]>SEPARATION>legs(hi)[0]
    for _ in range(52):
        p=(lo+hi)/2
        if legs(p)[0]>SEPARATION:
            lo=p
        else:
            hi=p
    rt=(lo+hi)/2
    angular,time,b,derivative=legs(rt)
    return {"turning_radius":float(rt),"impact_constant":float(b),"node_angle":float(angular),
            "echo_proper_time_at_R":float(time),"outgoing_angle_relative_inward_radius_deg":
                math.degrees(math.asin(b*lapse(R,mu)/R)),
            "derivative_echo_wrt_eta_fixed_endpoints":float(derivative)}


def curvature(eta):
    r=4.
    S=r*(1+eta)
    Sp=1+eta
    Spp=-1.5*r*eta
    kr=-Spp/S
    kt=(1-Sp**2)/S**2
    return {"S":S,"circumference":2*math.pi*S,"K_radial_angular":kr,"K_angular_angular":kt,
            "three_spatial_scalar_curvature":4*kr+2*kt}


def run():
    flat=ray(0.,0.,64)
    analytic=4*math.sqrt(R**2-B_FLAT**2)
    assert max(abs(flat["turning_radius"]-B_FLAT),abs(flat["echo_proper_time_at_R"]-analytic))<1e-9
    plain=ray(0.,MU,96)
    shell=ray(.01,MU,96)
    lower=ray(.01,MU,40)
    step=.00005
    derivative=(ray(step,MU,64)["echo_proper_time_at_R"]-ray(-step,MU,64)["echo_proper_time_at_R"])/(2*step)
    assert abs(shell["echo_proper_time_at_R"]-lower["echo_proper_time_at_R"])<1e-8
    assert abs(derivative/plain["derivative_echo_wrt_eta_fixed_endpoints"]-1)<2e-7
    radial_inner=3.
    radial_echo=2*lapse(R,MU)*(R-radial_inner+MU*math.log((R-MU)/(radial_inner-MU)))
    significance=(1.01-0.)/.03
    return {"units":"c=1, reference radial length=1; continuum test",
            "mu":MU,"outer_radius":R,"nominal_flat_impact":B_FLAT,"fixed_endpoint_angle_rad":SEPARATION,
            "radial_roundtrip_common":{"mirror_radius":radial_inner,"proper_time_at_R":radial_echo,
                 "inner_to_outer_frequency_ratio":lapse(radial_inner,MU)/lapse(R,MU)},
            "initial_radial_acceleration_of_released_mass_relative_to_static_stations":
                {str(r):-MU/(r*r*lapse(r,MU)) for r in [1.5,3.,4.,9.]},
            "no_lapse_no_annulus":flat,"lapse_only":plain,"same_lapse_plus_annulus":shell,
            "fixed_endpoint_echo_difference":shell["echo_proper_time_at_R"]-plain["echo_proper_time_at_R"],
            "40_to_96_echo_change":abs(lower["echo_proper_time_at_R"]-shell["echo_proper_time_at_R"]),
            "finite_difference_fermat_check":derivative,"spatial_curvature_r4_flat":curvature(0.),
            "spatial_curvature_r4_annulus":curvature(.01),
            "jupiter_same_radial_template":{"GR_maximum_microas":1190.,"fixed_index_prediction_microas":1190./2,
                 "published_radial_gamma":1.01,"reported_width":.03,"conditional_difference_in_reported_widths":significance,
                 "experiment":"https://arxiv.org/abs/astro-ph/0302294",
                 "authors_radial_report":"https://doi.org/10.1017/S1743921308019613"}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:compare(a[k],b[k])
    elif isinstance(a,str):
        assert a==b
    else:
        assert math.isclose(a,b,rel_tol=2e-8,abs_tol=5e-10),(a,b)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    opts=cli.parse_args()
    out=run()
    target=HERE/"independent_results.json"
    if opts.check:
        compare(out,json.loads(target.read_text(encoding="utf-8")))
        print("3425 independent --check passed")
    else:
        target.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
