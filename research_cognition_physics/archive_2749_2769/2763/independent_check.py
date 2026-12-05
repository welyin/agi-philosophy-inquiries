"""Parallel transport on two future-directed piecewise timelike arms; independent midpoint Cayley."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ETA = np.diag([1.,-1.,-1.,-1.])


def metric_gradient(point, aa, bb):
    _, x, y, _ = point
    metric = ETA.copy()
    metric[0,3] = metric[3,0] = aa*x*x+bb*y*y
    dg = np.zeros((4,4,4))
    dg[1,0,3] = dg[1,3,0] = 2*aa*x
    dg[2,0,3] = dg[2,3,0] = 2*bb*y
    # Lower-index connection with axes (rho, mu, nu).
    lower = (dg.transpose(1,0,2)+dg.transpose(1,2,0)-dg)/2
    return np.einsum("ar,rmn->amn", np.linalg.inv(metric), lower)


def arm(a,b, aa,bb, steps):
    point = np.zeros(4)
    transfer = np.eye(4)
    for leg in (a,b):
        step = leg/steps
        for i in range(steps):
            conn = metric_gradient(point+(i+0.5)*step,aa,bb)
            coeff = np.einsum("amn,m->an",conn,step)
            transfer = np.linalg.solve(np.eye(4)+coeff/2,(np.eye(4)-coeff/2) @ transfer)
        point += leg
    return transfer


def holonomy(aa,bb,j,h,v):
    a = np.zeros(4)
    a[0],a[j] = h,v*h
    b = np.zeros(4)
    b[0],b[j] = h,-v*h
    right,left = arm(a,b,aa,bb,36),arm(b,a,aa,bb,36)
    hmat = np.linalg.solve(left,right)
    np.testing.assert_allclose(hmat.T @ ETA @ hmat,ETA,atol=2e-8)
    return ETA @ (hmat-np.eye(4))/(2*v*h*h)


def curvature_from_metric(aa,bb):
    gamma0=metric_gradient(np.zeros(4),aa,bb)
    assert np.linalg.norm(gamma0)==0
    step=2e-5
    der = np.array([(metric_gradient(step*e,aa,bb)-metric_gradient(-step*e,aa,bb))/(2*step) for e in np.eye(4)])
    mixed=der.transpose(1,3,0,2)-der.transpose(1,3,2,0)
    ric=np.einsum("abad->bd",mixed)
    return ric[0,3]


def run():
    v=0.64
    results=[]
    for a,b in [(0.,0.73),(0.,-0.73),(0.42,-0.42),(0.31,0.77)]:
        ric=curvature_from_metric(a,b)
        np.testing.assert_allclose(ric,a+b,atol=1e-10)
        at=[]
        for h in [0.12,0.06,0.03]:
            x=holonomy(a,b,1,h,v)
            y=holonomy(a,b,2,h,v)
            if a==0:
                np.testing.assert_allclose(x,0.,atol=1e-14)
            at.append(float(y[2,3]-x[3,1]))
        np.testing.assert_allclose(at[-1],ric,atol=5e-7)
        results.append({"A":a,"B":b,"ricci_03":round(float(ric),7),
                        "two_timed_loops": [round(f,8) for f in at]})
    return {"checks":"PASS","proper_time_per_broken_arm":"2h*sqrt(1-v^2)",
            "same_meeting_event":[2,0,0,0],"meeting_time_unit":"h",
            "curvature_from_independent_connection_and_optical_loops":results}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    output=Path(__file__).with_name("independent_results.json")
    blob=(json.dumps(run(),indent=2)+"\n").encode()
    if args.check:
        assert output.read_bytes()==blob
    else:
        with output.open("xb") as f:
            f.write(blob)
    print("2763 independent verified",hashlib.sha256(blob).hexdigest()[:12])
