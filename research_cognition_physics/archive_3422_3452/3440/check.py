"""Two-way radar and torque-free spin for a static cone and a flat bent slice."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def transported_spin(sweep, v, steps):
    gamma = 1/math.sqrt(1-v*v)
    def rhs(alpha, spin):
        co,si = math.cos(alpha),math.sin(alpha)
        velocity = gamma*np.array([1.,-v*si,v*co])
        return -gamma*v*(co*spin[1]+si*spin[2])*velocity
    spin=np.array([0.,1.,0.])
    da=sweep/steps
    for i in range(steps):
        a=i*da
        k1=rhs(a,spin)
        k2=rhs(a+da/2,spin+da*k1/2)
        k3=rhs(a+da/2,spin+da*k2/2)
        k4=rhs(a+da,spin+da*k3)
        spin=spin+da*(k1+2*k2+2*k3+k4)/6
    co,si=math.cos(sweep),math.sin(sweep)
    radial=co*spin[1]+si*spin[2]
    tangent=gamma*(-v*spin[0]-si*spin[1]+co*spin[2])
    assert abs(radial**2+tangent**2-1)<1e-8
    assert abs(radial-math.cos(gamma*sweep))<2e-8
    assert abs(tangent+math.sin(gamma*sweep))<2e-8
    return [radial,tangent]


def compute(cfg):
    parent=json.loads((HERE/cfg["measured_hinges"]).read_bytes())
    r1,r2=cfg["rings"]
    assert cfg["core"]<r1<r2
    rows=[]
    for n in cfg["occupations"]:
        deficit=parent["observations"][n]["central_equatorial_polar_deficits"][0]
        s=1-deficit/(2*math.pi)
        f=s*r2
        base={"n":n,"deficit":deficit,"slope":s,"outer_circumference":2*math.pi*f,
              "slice_radial_interval":r2-r1,"static_echo":2*(r2-r1),"flat_echo":2*s*(r2-r1),
              "round_trip_angular_time_both":2*math.pi*f,"cone_to_flat_acceleration_ratio":s}
        speeds=[]
        for v in cfg["test_speeds"]:
            gamma=1/math.sqrt(1-v*v)
            pair=[]
            for sweep,rad in ((2*math.pi*s,f/s),(2*math.pi,f)):
                components=transported_spin(sweep,v,cfg["integrator_steps"])
                pair.append({"proper_acceleration":gamma**2*v*v/rad,"final_radial_tangent":components,
                             "returned_angle_signed":math.atan2(components[1],components[0])})
            speeds.append({"v":v,"torque_free_static_cone":pair[0],"torque_free_flat":pair[1],
                           "predicted_continuous_angle_difference":gamma*deficit,
                           "traveling_clock_elapsed":2*math.pi*f/(v*gamma)})
        base["round_trips"]=speeds
        rows.append(base)
    tol=cfg["ratio_systematic_allowance"]
    assert rows[1]["slope"]*(1-tol)>1+tol
    return rows


def near(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(near(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(near(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=2e-9)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    data=compute(cfg)
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert near(data,json.loads(path.read_bytes()))
        print("3440 finite radar, adopted clock times and integrated Fermi-Walker readouts checked.")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
