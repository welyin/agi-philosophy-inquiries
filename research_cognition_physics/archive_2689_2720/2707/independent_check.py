"""Test the sharp radius and the two fixed redirections at an orthogonal pair."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
E0 = np.eye(4)[0]


def receipt_distance(a,b):
    return np.sqrt(max(0., 1-min(1.,float(abs(a@b))**2)))/4


def midpoint(x,y):
    if x@y<0:
        y = -y
    return (x+y)/np.linalg.norm(x+y)


def verify():
    rng = np.random.default_rng(2707)
    plane_turn = np.eye(4)
    plane_turn[:2,:2] = [[0,-1],[1,0]]
    normal_turn = np.eye(4)
    normal_turn[2:,2:] = [[0,-1],[1,0]]
    lower = np.sqrt(3)/8
    cases = [np.array([1.,0.,1.,0.])/np.sqrt(2)]
    cases += [v/np.linalg.norm(v) for v in rng.normal(size=(180,4))]
    worst = min(max(receipt_distance(u,plane_turn@u),
                    receipt_distance(u,normal_turn@u)) for u in cases)
    assert abs(worst-lower)<1e-12
    # The two lines at opposite sides of the limiting ball are orthogonal.
    edge = np.array([1.,1.,0.,0.])/np.sqrt(2)
    opposite = np.array([1.,-1.,0.,0.])/np.sqrt(2)
    assert abs(edge@opposite)<1e-12
    assert np.linalg.norm(np.outer(plane_turn@edge,plane_turn@edge)-
                          np.outer(opposite,opposite))<1e-12
    # Directly interrogate arbitrary representatives in the open angular ball.
    largest = 0.
    for i in range(128):
        vectors = []
        for _ in range(2):
            tangent = rng.normal(size=3)
            angle = rng.uniform(0,np.pi/4)
            vectors.append(np.r_[np.cos(angle),np.sin(angle)*tangent/np.linalg.norm(tangent)])
        x,y = vectors
        new = midpoint(x,(-1)**i*y)
        assert new@E0>1/np.sqrt(2) and x@y>0
        rot = np.eye(4)
        rot[1:,1:] = np.linalg.qr(rng.normal(size=(3,3)))[0]
        a,b = midpoint(rot@x,rot@y), rot@new
        largest = max(largest,np.linalg.norm(np.outer(a,a)-np.outer(b,b)))
    assert largest<1e-12
    return {"round":2707,"radius_in_original_delivery_metric":round(1/(4*np.sqrt(2)),10),
            "sharp_two_redirection_worst_defect":round(float(worst),10),
            "tested_endpoints_at_orthogonal_pair":len(cases),"open_ball_pairs":128,
            "largest_projector_discrepancy_12dp":round(float(largest),12)}


if __name__=="__main__":
    data=(json.dumps(verify(),indent=2)+"\n").encode()
    path=HERE/"independent_results.json"
    if "--check" in sys.argv or path.exists():
        assert path.read_bytes()==data
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("2707 independent PASS",hashlib.sha256(data).hexdigest()[:12])
