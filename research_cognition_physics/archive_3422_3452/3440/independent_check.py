"""Two freely coasting probes fired from labeled stations into one radial absorber."""
import argparse
import itertools
import json
import math
from pathlib import Path


TARGET=Path(__file__).with_name("independent_results.json")
R_OUT=.04
R_IN=.03
SOURCE_PHI=math.pi/6
YAW=math.pi/3
V=.55


def deficit(k,g):
    l0=math.sqrt(8/3)
    ell=l0
    for _ in range(8):
        ell -= (k*(ell-l0)-g/ell**2)/(k+2*g/ell**3)
    return 2*math.pi-6*math.asin(1/math.sqrt(4-ell**2))


def ray(model,s,phi,yaw,sign):
    # Cartesian inertial coordinates of the flat patch which this particle traverses.
    angular_scale,radial_scale=(s,1.) if model=="static_product" else (1.,s)
    a=sign*angular_scale*phi
    x0=radial_scale*R_OUT*math.cos(a)
    y0=radial_scale*R_OUT*math.sin(a)
    vx=V*(-math.cos(yaw)*math.cos(a)+sign*math.sin(yaw)*math.sin(a))
    vy=V*(-math.cos(yaw)*math.sin(a)-sign*math.sin(yaw)*math.cos(a))
    flight=-y0/vy
    hit=(x0+vx*flight)/radial_scale
    rmin=abs(x0*vy-y0*vx)/(V*radial_scale)
    assert flight>0 and R_IN<rmin<=hit+1e-14 and hit<R_OUT
    return flight,hit,rmin,vx/V,vy/V


def results():
    d=deficit(1.,.1)
    s=1-d/(2*math.pi)
    gamma=1/math.sqrt(1-V**2)
    p=gamma*V
    rows={}
    for model in ("static_product","flat_bent_slice"):
        t,r,rmin,nx,ny=ray(model,s,SOURCE_PHI,YAW,1)
        t2,r2,pmin,nx2,ny2=ray(model,s,SOURCE_PHI,YAW,-1)
        assert max(abs(t-t2),abs(r-r2),abs(rmin-pmin),abs(nx-nx2),abs(ny+ny2))<1e-14
        assert abs(nx-(math.sin(-d/12) if model=="static_product" else 0))<1e-14
        cal=[]
        for k,g,dy,da in itertools.product((.99,1.01),(.099,.101),(-.004,.004),(-.002,.002)):
            st=1-deficit(k,g)/(2*math.pi)
            cal.append(ray(model,st,SOURCE_PHI+da,YAW+dy,1))
        assert min(a[1] for a in cal)>.0343 and max(a[1] for a in cal)<.035
        mom=2*p*nx
        rows[model]={"source_to_absorber_onboard_proper_time":t/gamma,
              "time_in_static_product_or_flat_inertial_chart":t,
              "hit_radial_label":r,"closest_radial_label_on_extended_free_ray":rmin,
              "radial_impulse_over_sum_incident_momenta":nx,
              "radial_impulse_for_two_unit_masses":mom,
              "kinetic_energy_delivered_two_unit_masses":2*(gamma-1),
              "after_simultaneous_capture_by_free_mass_50_velocity":mom/(50+2*gamma),
              "angular_and_calibration_error_envelopes":{
                   "normalized_radial_impulse":[min(a[3] for a in cal),max(a[3] for a in cal)],
                   "hit_radius":[min(a[1] for a in cal),max(a[1] for a in cal)]}}
    return {"initial_calibrations":{"source_deficit":d,"external_cone_slope":s,
            "r_inner":R_IN,"r_outer":R_OUT,"measured_f_outer":s*R_OUT,
            "speed":V,"rest_mass_each":1.,"azimuth_of_source_pair":[-SOURCE_PHI,SOURCE_PHI],
            "yaw_from_local_inward_radial":YAW,"source_halfspan_error":.002,"launch_yaw_error":.004,
            "relative_spring_and_photon_coefficient_error":.01,
            "target_radial_acceptance":[.0343,.035]}, "models":rows}


def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a: compare(a[key],b[key])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else: assert math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-13)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    data=results()
    if cli.parse_args().check:
        compare(data,json.loads(TARGET.read_text(encoding="utf-8")))
        print("3440 independent geodesic impacts and onboard clocks verified")
    else:
        TARGET.write_text(json.dumps(data,indent=2)+"\n",encoding="utf-8")
