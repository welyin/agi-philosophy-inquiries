"""Check quadrupolar transport directly by moving mass, and predict a third local readout."""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss

HERE=Path(__file__).resolve().parent


def lagrangian_test(order,external):
    roots,w=leggauss(order)
    rr, mu=np.meshgrid((roots+1)/2,roots,indexing="ij")
    # Axisymmetric quadrature, factors of 2 pi cancel after unit-mass normalization.
    weight=w[:,None]/2*w[None,:]*rr**2*(1+.6*(1-rr**2))
    weight/=weight.sum()
    radial=rr*np.sqrt(1-mu*mu); height=rr*mu
    # f = z^2-(x^2+y^2)/2; grad f = (-x,-y,2z).
    grad_norm=radial**2+4*height**2
    moment=(weight*radial**2).sum()
    cross=(weight*grad_norm).sum()
    np.testing.assert_allclose(cross,3*moment)
    # A first-order rotation about the z axis leaves all exterior quadrupole readings unchanged.
    result={}
    for twist in (0.,1.5):
        kinetic=(weight*(grad_norm+twist**2*radial**2)).sum()
        assert cross**2<=kinetic*3*moment+1e-14
        modes=[]
        for radius in external:
            def exterior(displacement):
                new_radius_sq=radial**2*((1-displacement)**2+(twist*displacement)**2)
                new_z=height*(1+2*displacement)
                return (weight/np.sqrt((radius-new_z)**2+new_radius_sq)).sum()
            d=1e-4
            def central(step):
                return (exterior(step)-exterior(-step))/(2*step)
            extrap=(4*central(d/2)-central(d))/3
            modes.append(radius**3*extrap)
        np.testing.assert_allclose(modes,[cross]*len(external),rtol=3e-10)
        result[str(twist)]={"mean_squared_displacement":kinetic,"potential_inferred_moments":modes}
    return {"normalized_polar_moment":moment,"quadrupole_derivative":cross,"velocities":result}


def compute(cfg):
    r=cfg["common_topographic_radius_km"]
    convert=(cfg["gravity_reference_radius_km"]/r)**5
    k=cfg["monthly_k2"]*convert;dk=cfg["stated_k2_error"]*convert
    h,dh=cfg["laser_h2"],cfg["stated_h2_error"]
    omega=2*np.pi/(cfg["illustrative_period_days"]*86400)
    scale=omega**2*r**3/(2*cfg["lunar_GM_km3_s2"])
    def gamma(kk,hh):
        return 1+hh-1.5*kk+scale*hh
    return {"reference_converted_k2":k,"minimum_rms_over_polar_motion":k/(h*np.sqrt(2)),
            "minimum_rms_ratio_if_endpoint_errors_worst":(k-dk)/((h+dh)*np.sqrt(2)),
            "surface_gravimeter_ratio_quasistatic":1+h-1.5*k,
            "moving_support_acceleration_correction":h*scale,"surface_apparent_tide_ratio":gamma(k,h),
            "endpoint_box_for_surface_ratio":[gamma(k+dk,h-dh),gamma(k-dk,h+dh)],
            "mass_transport_test":{str(n):lagrangian_test(n,cfg["numerical_exterior_radii"])
                                   for n in cfg["test_radial_orders"]}}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:
            compare(a[k],b[k])
    else:
        np.testing.assert_allclose(a,b,rtol=1e-9,atol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    r=compute(json.loads((HERE/"independent_inputs.json").read_bytes()))
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        compare(r,json.loads(path.read_bytes()))
        print("3290 direct displaced-mass potential, kinetic bound and local gravimeter response verified")
    else:
        path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
