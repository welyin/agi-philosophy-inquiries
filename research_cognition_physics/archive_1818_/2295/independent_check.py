"""Five distance registers: mechanically compatible updates and one paid timing change."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
EDGES = list(combinations(range(5), 2))
SATELLITES = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3)
POINTS = np.vstack((np.zeros(3),SATELLITES))


def distances(points):
    return np.array([np.sum((points[i]-points[j])**2) for i,j in EDGES])


def gram(z):
    d = np.zeros((5,5))
    for edge, value in zip(EDGES,z,strict=True):
        i,j = edge
        d[i,j]=d[j,i]=value
    return (d[0,1:,None]+d[0,None,1:]-d[1:,1:])/2


def closure(z):
    return np.linalg.det(gram(z))


def space_form(k):
    if k == 0:
        outside_sq = 8/3
    elif k > 0:
        outside_sq = (2*np.arcsin(np.sqrt(2/3)*np.sin(np.sqrt(k)))/np.sqrt(k))**2
    else:
        outside_sq = (2*np.arcsinh(np.sqrt(2/3)*np.sinh(np.sqrt(-k)))/np.sqrt(-k))**2
    return np.array([1 if i==0 else outside_sq for i,j in EDGES])


def run():
    z = distances(POINTS)
    one = np.eye(10)[EDGES.index((1,2))]
    jac = np.zeros((10,15))
    for row,(i,j) in enumerate(EDGES):
        dz=2*(POINTS[i]-POINTS[j])
        jac[row,3*i:3*i+3]=dz
        jac[row,3*j:3*j+3]=-dz
    assert np.linalg.matrix_rank(jac)==9
    rng=np.random.default_rng(2295)
    for _ in range(20):
        np.testing.assert_allclose(closure(distances(POINTS+rng.normal(0,.12,(5,3)))),0,atol=3e-14)
    curvature_tangent = np.array([0 if i==0 else -8/27 for i,j in EDGES])
    # Find an actual velocity field on the four satellite trajectories at fixed centre.
    velocity, *_ = np.linalg.lstsq(jac[:,3:],curvature_tangent+16*one/9,rcond=None)
    velocity=velocity.reshape(4,3)
    np.testing.assert_allclose(np.sum(velocity*SATELLITES,axis=1),0,atol=2e-15)
    np.testing.assert_allclose(jac[:,3:]@velocity.ravel(),curvature_tangent+16*one/9,atol=4e-15)
    def flat(e):
        moved=SATELLITES+e*velocity
        moved/=np.linalg.norm(moved,axis=1,keepdims=True)
        return distances(np.vstack((np.zeros(3),moved)))

    def response(q):
        # Nonlinear baseline and a component invisible on every compatible flat history.
        weights=np.arange(1,11)/55
        return np.array([np.sin(weights@q),q[2]*q[8]/5,1.3*closure(q)])

    h=2e-5
    def slope(f):
        return (f(h)-f(-h))/(2*h)
    direct=slope(lambda k:response(space_form(k)))
    inferred=slope(lambda t:response(flat(t)))-16*slope(lambda t:response(z+t*one))/9
    np.testing.assert_allclose(direct,inferred,atol=8e-10,rtol=0)
    for d in (-.08,.08):
        np.testing.assert_allclose(closure(z+d*one),-16*d/27-2*d*d/9,atol=1e-14)
    np.testing.assert_allclose(slope(lambda k:closure(space_form(k))),256/243,atol=8e-10)
    # Two Ramsey calibration outcomes; the true geometric prediction uses the measured
    # response, not an adjusted phase after seeing the curvature holdout.
    delays=[-.08,.08]
    receipts=[(1+np.sin(10*closure(z+d*one)))/2 for d in delays]
    fitted=[np.arcsin(2*p-1)/closure(z+d*one) for p,d in zip(receipts,delays,strict=True)]
    np.testing.assert_allclose(fitted,10,atol=1e-14)
    held=[]
    for k in (-.04,.04):
        D=closure(space_form(k))
        held.append([k,round(float(D),12),round(float((1+np.sin(np.mean(fitted)*D))/2),12)])
    return {"independent_flat_directions":int(np.linalg.matrix_rank(jac)),
            "distance_order":[list(e) for e in EDGES],
            "compensating_satellite_velocities":np.round(velocity,10).tolist(),
            "curvature_response_direct":np.round(direct,9).tolist(),
            "from_flat_motion_and_one_link_intervention":np.round(inferred,9).tolist(),
            "calibrating_squared_distance_changes":delays,
            "plus_y_probabilities_from_link_intervention":np.round(receipts,12).tolist(),
            "curved_holdout_k_determinant_plus_y":held}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=raw:
            raise SystemExit("Changed flat actuation, programmed timing or curved response.")
    else:
        path.write_bytes(raw)
    print("2295 independent",sha256(raw).hexdigest()[:12])
