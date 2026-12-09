"""Freely equilibrated charged/radiation shells with a canonical positive exterior scalar."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def matter(y, law):
    if law == "affine":
        return y,1.,0.
    val=math.exp(y-1)
    return val,val,val


def system(r, y, p, b, d, law):
    a, ap, app = matter(y,law)
    m, s, g = d["rest_mass"],d["proper_surface_coefficient"],d["scalar_stiffness_inverse"]
    diff = p-y
    surf = s*r*r*a**3
    field = r*diff**2/(2*g)
    energy = m*a+surf+b/r+field
    grad = np.array([2*s*r*a**3-b/r**2+diff**2/(2*g),
                     ap*(m+3*s*r*r*a**2)-r*diff/g])
    off=6*s*r*a*a*ap-diff/g
    hess=np.array([[2*s*a**3+2*b/r**3,off],
                   [off,app*(m+3*s*r*r*a*a)+6*s*r*r*a*ap**2+r/g]])
    return energy,grad,hess,r*diff/g


def solve(p, b, data, law, fixed_radius=None):
    r=(b/(2*data["proper_surface_coefficient"]))**(1/3) if fixed_radius is None else fixed_radius
    y=p-.06
    for unused in range(65):
        energy,grad,hess,source=system(r,y,p,b,data,law)
        residual=np.linalg.norm(grad if fixed_radius is None else grad[1:])
        if residual < 1e-11:
            break
        step=np.linalg.solve(hess,grad) if fixed_radius is None else np.array([0.,grad[1]/hess[1,1]])
        for i in range(24):
            rr,yy=np.array([r,y])-step*2**-i
            if rr<=0 or yy<=0:
                continue
            test=system(rr,yy,p,b,data,law)[1]
            if np.linalg.norm(test if fixed_radius is None else test[1:]) < residual:
                break
        else:
            raise ArithmeticError("failed to descend residual")
        r,y=rr,yy
    else:
        raise ArithmeticError("failed to equilibrate")
    assert np.min(np.linalg.eigvalsh(hess)) > 0
    a,ap,_ = matter(y,law)
    np.testing.assert_allclose(energy-(a/ap+p-y)*source,-r*grad[0],atol=2e-10)
    return r,y,energy,source,grad[0]


def run(d):
    p=d["reference_background"]
    checks={}
    for law in ("affine","exponential"):
        cases=[]
        for b in d["radiation_loads"]:
            r,y,e,q,_=solve(p,b,d,law)
            step=1e-5
            pplus=solve(p+step,b,d,law)[2]
            pminus=solve(p-step,b,d,law)[2]
            np.testing.assert_allclose((pplus-pminus)/(2*step),q,rtol=2e-8)
            g=d["scalar_stiffness_inverse"]
            rprobe=10*r
            exterior=y+(p-y)*(1-r/rprobe)
            np.testing.assert_allclose(rprobe*(p-exterior)/g,q)
            cases.append({"load":b,"radius":r,"surface_scalar":y,"whole_energy":e,
                          "source_from_far_field":q,"source_per_unit_energy":q/e})
        previous,last=cases[1],cases[-1]
        prediction=previous["source_per_unit_energy"]*last["whole_energy"]
        checks[law]={"shells":cases,"one_load_calibrated_source_for_last":prediction,
                     "fractional_prediction_error":round(prediction/last["source_from_far_field"]-1,10)}
    r0=checks["affine"]["shells"][1]["radius"]
    r,y,e,q,slope=solve(p,d["radiation_loads"][1],d,"affine",r0*d["held_radius_fraction"])
    np.testing.assert_allclose(p*q-e,r*slope)
    s=d["S2"]
    a_grav=s["central_mass_in_solar_masses"]*s["solar_GM_m3_s2"]/s["light_m_s"]**2
    semimajor=s["semimajor_mas"]*1e-3*s["distance_pc"]*s["AU_m"]
    compactness=a_grav/(semimajor*(1-s["eccentricity"]**2))
    radians_to_arcmin=60*180/math.pi
    scalar=-2*math.pi*compactness/(1+math.sqrt(1-compactness))
    gr=6*math.pi*compactness
    orbit={"central_values_are_a_joint_fit_not_independent_raw_measurements":True,
           "GM_over_latus_c_squared":compactness,
           "scalar_apsidal_arcmin_per_orbit":scalar*radians_to_arcmin,
           "GR_first_order_arcmin_per_orbit":gr*radians_to_arcmin,
           "measured_template_coefficient":s["f_SP"]}
    assert abs(scalar/gr+1/6)<1e-5
    return {"S2_conditional_orbit":orbit,"models":checks,"clamped_affine":{"radius":r,"energy":e,"source":q,
             "omitted_support_virial":r*slope,"source_minus_energy":q-e}}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
