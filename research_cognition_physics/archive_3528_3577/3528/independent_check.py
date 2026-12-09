"""Compare finite-radius Gauss-compatible sources using analytic and surface integrals."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
C=json.loads((ROOT/"independent_inputs.json").read_bytes())
P=np.diag([-1.,-1.,2.])/math.sqrt(3)


def surface(order, radius):
    z,w=np.polynomial.legendre.leggauss(order)
    phi=2*math.pi*np.arange(2*order)/(2*order)
    r=np.sqrt(1-z*z)
    n=np.stack(np.broadcast_arrays(r[:,None]*np.cos(phi),r[:,None]*np.sin(phi),z[:,None]),axis=-1).reshape(-1,3)
    weights=np.repeat(w/(4*order),2*order)
    sources=(3/radius)*weights[:,None]*(n@P.T)
    assert np.linalg.norm(sources.sum(axis=0))<1e-12
    assert np.linalg.norm((n*radius).T@sources-P)<1e-12
    return radius*n,sources


def integral(positions,source,other,charge,sep):
    total=0.
    for x,p in zip(positions,source):
        R=sep+other-x
        r=np.linalg.norm(R,axis=1)
        n=R/r[:,None]
        total+=sum((7*(charge@p)+np.sum(charge*n,axis=1)*(n@p))/r)
    return total*C["stiffness"]/(16*math.pi)


def run():
    a,b=C["radii"]
    h=(a*a+b*b)/10
    out=[]
    sources=[(*surface(o,a),*surface(o,b)) for o in C["quadrature_orders"]]
    for d in C["separations"]:
        for angle in C["angles_deg"]:
            theta=math.radians(angle)
            n=np.array([math.sin(theta),0,math.cos(theta)])
            z=n[2]**2
            dip=3+18*z-45*z*z
            tail=2*h*(27-270*z+315*z*z)
            value=C["stiffness"]/(16*math.pi)*(dip/d**3+tail/d**5)
            reads=[integral(*src,d*n) for src in sources]
            assert abs(reads[-1]-value)<3e-10
            out.append({"distance":d,"axis_angle_deg":angle,"point_coefficient":dip,
                        "finite_energy":value,"integrals":reads})
    return out


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--check",action="store_true")
    result=run()
    path=ROOT/"independent_results.json"
    if args.parse_args().check:
        old=json.loads(path.read_bytes())
        assert len(old)==len(result)
        for a,b in zip(result,old):
            assert a.keys()==b.keys()
            for k in a:
                assert np.allclose(a[k],b[k],rtol=1e-7,atol=1e-11)
        print("3528 finite balanced shells and tensor Gauss Green kernel verified")
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
