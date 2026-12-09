"""Collective density response of the number-conserving clock, including the Dirac sea."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def solve(length,angle,n0,j,bulk,static):
    k=2*np.pi*(np.arange(length)+.5)/length
    f=2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k))
    x,y,z=np.ix_(f,f,f)
    E=np.sqrt(x*x+y*y+z*z)
    Ep=np.roll(E,-1,axis=2)
    prod=x*x+y*y+z*np.roll(f,-1)[None,None,:]
    gap=E+Ep
    o=np.maximum(0.,1-prod/(E*Ep))
    de=(E-Ep)**2
    q=2*np.pi/length
    lap=4*math.sin(q/2)**2
    ky=static+bulk
    kt=2*j*lap
    def kernels(w):
        den=gap**2-w*w
        return (2*np.mean(o*de/(4*gap*den)),2*np.mean(o*gap/den))
    def det(w):
        iy,ct=kernels(w)
        return (ky-w*w*iy)*(kt-w*w*ct)-n0*n0*w*w
    # Both matter inertias are nonnegative below the microscopic two-band threshold.
    hi=math.sqrt(ky*kt)/n0
    assert 2*hi < .1*gap.min() and det(0)>0 and det(hi)<=1e-16
    lo=0.
    for _ in range(38):
        mid=(lo+hi)/2
        if det(mid)>0:
            lo=mid
        else:
            hi=mid
    w=(lo+hi)/2
    iy,ct=kernels(2*w)
    kdynamic=ky-4*w*w*iy-n0*n0*4*w*w/(kt-4*w*w*ct)
    assert kdynamic<0
    return dict(length=length,bulk=bulk,pole=w,period=2*math.pi/w,pole_over_q=w/q,pole_over_q2=w/q**2,
                continuum_edge=float(gap.min()),amplitude_ratio_at_double_pole=ky/kdynamic,
                ideal_pump_shot_noise=math.sqrt(2/(n0*length**3)))


def run(cfg):
    prev=json.loads((HERE/cfg["clock"]).read_text(encoding="utf8"))
    material=json.loads((HERE/cfg["material"]).read_text(encoding="utf8"))[-1]["root"]
    n0,j=cfg["n0"],cfg["Jn0"]
    rows=[]
    for old in prev["finite_periodic_boxes"]:
        if old["length"]<=cfg["largest_box"]:
            for bulk in cfg["bulk_compression"]:
                rows.append(solve(old["length"],material["angle"],n0,j,bulk,old["total_kernel"]))
    base=prev["total_massless_gradient"]
    return dict(ideal_quadratic_coefficient=math.sqrt(2*j*base)/n0,
                example_linear_speed=math.sqrt(2*j*cfg["bulk_compression"][1])/n0,
                example_static_length=math.sqrt(base/cfg["bulk_compression"][1]),rows=rows)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=2e-8,abs_tol=1e-11)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    check=ap.parse_args().check
    data=run(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    p=HERE/"results.json"
    if check:
        assert same(data,json.loads(p.read_text(encoding="utf8")))
    else:
        p.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(data["ideal_quadratic_coefficient"],[(r["length"],r["bulk"],r["period"]) for r in data["rows"]])
