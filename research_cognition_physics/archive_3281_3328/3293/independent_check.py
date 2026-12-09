"""Quadrupole spectral weight, shape dependence and gravitational-charge controls."""
import argparse
import json
from math import isclose, log, sqrt, tanh
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def shell_lines(spec,beta,n,stretch):
    m,b,w=spec["inertial_mass"],spec["anchor_radius"],spec["trap_frequency"]
    mat=np.diag(np.sqrt(np.arange(1,n)/(2*m*w)),1)
    x=mat+mat.T
    weights=np.exp(-beta*w*np.arange(n))
    weights/=sum(weights)
    strengths=np.zeros(2)
    c=0.
    quad=0.
    for axis in range(3):
        coeff=(-0.5,-0.5,1.)[axis]
        for direction in range(3):
            for sign in (-1,1):
                center=(sign*b*(stretch if axis==2 else 1.)) if axis==direction else 0.
                sq=(x+center*np.eye(n))@(x+center*np.eye(n))
                moment=m*weights@sq.diagonal()
                quad+=coeff*moment
                if axis!=2:
                    c+=moment
                for d in (1,2):
                    amp=m*coeff*np.diag(sq,d)
                    strengths[d-1]+=2*d*w*((weights[:-d]-weights[d:])@amp**2)
    total=sum(strengths)
    assert isclose(total,3*c+4*quad,rel_tol=1e-12)
    if stretch==1:
        assert abs(quad)<1e-12
        assert np.allclose(strengths,[12*m*b*b,18/(w*tanh(beta*w/2))])
    return strengths,c,quad


def continuum_average(lower,upper,drive):
    integral=log((upper-drive)*(lower+drive)/((upper+drive)*(lower-drive)))/(2*drive)
    return integral/(upper-lower)


def calculate():
    cfg=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    shells=cfg["shells"]
    beta,n,drive=cfg["inverse_temperature"],cfg["one_coordinate_basis_size"],cfg["drive_frequency"]
    lines=np.array([shell_lines(s,beta,n,1.)[0] for s in shells])
    omega=np.array([[s["trap_frequency"],2*s["trap_frequency"]] for s in shells])
    total=float(lines.sum())
    z=np.array([s["alternative_charge_per_mass"] for s in shells])
    masses=np.array([s["inertial_mass"] for s in shells])
    assert isclose(masses@z,sum(masses))
    samples={}
    for label,mult in (("universal",np.ones_like(z)),("different_active",z),("same_nonuniversal_active_passive",z*z)):
        products=mult[:,None]*lines
        chi=float(np.sum(products/(omega**2-drive**2)))
        spectral=float(products.sum())
        bound=sqrt(drive**2+spectral/chi)
        inertial=sqrt(drive**2+total/chi)
        assert omega.min()<=bound
        if label!="universal":
            assert inertial<omega.min()
        samples[label]={"real_response":chi,"pair_spectral_sum":spectral,
                        "ceiling_from_actual_spectral_sum":bound,"ceiling_from_inertial_three_C":inertial}
    sheared=[shell_lines(s,beta,n,cfg["anisotropic_z_anchor_multiplier"]) for s in shells]
    shifted={"C":sum(v[1] for v in sheared),"static_Q":sum(v[2] for v in sheared),
             "actual_sum":sum(sum(v[0]) for v in sheared)}
    chi=samples["universal"]["real_response"]
    a=cfg["continuous_spectrum_lower_edge"]
    lo,hi=a,20.
    assert 1/(a*a-drive**2)>chi/total>continuum_average(a,hi,drive)
    for _ in range(64):
        mid=(lo+hi)/2
        if continuum_average(a,mid,drive)>chi/total:
            lo=mid
        else:
            hi=mid
    width_end=(lo+hi)/2
    assert isclose(continuum_average(a,width_end,drive)*total,chi)
    softer=cfg["comparison_soft_line"]
    share=cfg["comparison_soft_weight_fraction"]
    harder=sqrt(drive**2+(1-share)*total/(chi-share*total/(softer**2-drive**2)))
    assert isclose(share*total/(softer**2-drive**2)+(1-share)*total/(harder**2-drive**2),chi)
    return {"shell_oscillator_lines":lines.tolist(), "lowest_visible_frequency":float(omega.min()),
            "samples":samples,"anisotropic_shape_control":shifted,
            "same_response_and_sum_continuum_band":[a,width_end],
            "same_response_and_sum_visible_soft_and_hard_lines":[softer,harder]}


def compatible(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(compatible(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(compatible(v,w) for v,w in zip(a,b))
    return isclose(a,b,rel_tol=3e-10,abs_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate()
    path=HERE/"independent_results.json"
    if args.check:
        assert compatible(result,json.loads(path.read_text(encoding="utf-8")))
        print("3293 true mass quadrupole spectrum, shape correction, active charge and continuum controls verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
