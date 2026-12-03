"""Independent electromagnetic and optical predictions in a static product field."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
NODES=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3)
ORIGIN=np.array([1.,0.,0.])


def endpoint(tangent, a, b):
    # Central radial direction is coordinate 0; the other two are tangent to the sphere.
    length=np.linalg.norm(tangent)
    if length==0:
        return 0.,ORIGIN.copy()
    direction=tangent/length
    radial=direction[0]
    across=np.linalg.norm(direction[1:])
    chi=np.arcsin(radial*np.sin(length/b))
    gamma=b/a*np.arctan2(across*np.sin(length/b),np.cos(length/b))
    on_sphere=ORIGIN.copy()
    if across:
        on_sphere=np.r_[np.cos(gamma),direction[1:]*np.sin(gamma)/across]
    return chi,on_sphere


def optical_distance(p,q,a,b):
    chi,n=p
    other,m=q
    gamma=2*np.arcsin(np.clip(np.linalg.norm(n-m)/2,0,1))
    hav=np.sin((chi-other)/2)**2+np.cos(chi)*np.cos(other)*np.sin(a*gamma/(2*b))**2
    return 2*b*np.arcsin(np.sqrt(np.clip(hav,0,1)))


def tetra(a,b,length,shape):
    ends=[endpoint(x,a,b) for x in np.vstack((np.zeros(3),length*NODES@shape.T))]
    pair=np.zeros((5,5))
    for i,j in combinations(range(5),2):
        pair[i,j]=pair[j,i]=(optical_distance(ends[i],ends[j],a,b)/length)**2
    g=(pair[0,1:,None]+pair[0,None,1:]-pair[1:,1:])/2
    return np.linalg.det(g)


def right_diagonal(k,length):
    return 2*np.arcsin(np.sin(length*np.sqrt(k))/np.sqrt(2))/np.sqrt(k)


def solve_right(d,length,bracket):
    lo,hi=bracket
    if not right_diagonal(hi,length)<=d<=right_diagonal(lo,length):
        raise ValueError("Reading outside calibrated optical range")
    for _ in range(64):
        mid=(lo+hi)/2
        if right_diagonal(mid,length)>d:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def run():
    p=json.loads((HERE/"inputs.json").read_bytes())
    a,b=p["a_sphere"],p["b_time_factor"]
    length,err=p["right_arm"],p["diagonal_length_error"]
    k_t,k_r=1/a**2,1/b**2
    eigen=np.diag([k_t,k_r,k_r])  # sectional curvature of each perpendicular 2-plane
    axes=np.eye(3)*length
    end=[endpoint(x,a,b) for x in axes]
    observed=[optical_distance(end[1],end[2],a,b),optical_distance(end[0],end[1],a,b)]
    measured,intervals=[],[]
    for d in observed:
        measured.append(solve_right(d,length,p["curvature_bracket"]))
        intervals.append([solve_right(d+err,length,p["curvature_bracket"]),
                          solve_right(d-err,length,p["curvature_bracket"])])
    np.testing.assert_allclose(measured,[k_t,k_r],atol=2e-14)
    kt,kr=measured
    inferred_a,inferred_b=1/np.sqrt(kt),1/np.sqrt(kr)
    field_sq=(kt+kr)/2
    cosmological=(kt-kr)/2
    lam_interval=[(intervals[0][0]-intervals[1][1])/2,(intervals[0][1]-intervals[1][0])/2]
    source_interval=np.mean(intervals,axis=0)
    assert lam_interval[0]>0
    ratio=p["deformation_axis_ratio"]
    shapes=[np.eye(3),np.diag([ratio,ratio**-.5,ratio**-.5]),
            np.diag([ratio**-.5,ratio,ratio**-.5])]
    holdouts=[]
    for shape in shapes:
        det=tetra(inferred_a,inferred_b,p["tetrahedron_radius"],shape)
        np.testing.assert_allclose(det,tetra(a,b,p["tetrahedron_radius"],shape),atol=1e-14)
        leading=256/729*np.linalg.det(shape)**4*np.trace(eigen@np.linalg.inv(shape@shape.T))
        values=np.array([tetra(a,b,l,shape)/l**2 for l in (.16,.08,.04)])
        # Central reflection is an isometry at this point; leading finite-size error is O(l²).
        richardson=(4*values[2]-values[1])/3
        np.testing.assert_allclose(richardson,leading,atol=2e-8)
        holdouts.append({"finite_determinant":round(float(det),12),
                         "finite_ramsey_plus_y":round(float((1+np.sin(p["phase_per_closure"]*det))/2),12),
                         "predicted_small_radius_coefficient":round(float(leading),12),
                         "ratio_at_three_finite_radii":np.round(values,12).tolist()})
    # With ordinary electromagnetic energy calibrated independently, any additional
    # positive aligned Maxwell field consumes part of this same optical budget.
    e=p["visible_radial_E"]
    full_b=np.sqrt(field_sq-e**2)
    weak_b=.2
    residual=field_sq-e**2-weak_b**2
    np.testing.assert_allclose(e**2+weak_b**2+residual,field_sq)
    assert residual>0
    return {"tangent_and_radial_hypotenuses":np.round(observed,12).tolist(),
            "curvature_intervals_for_calibrated_arms":np.round(intervals,12).tolist(),
            "geometric_field_energy_8pi_rho_and_lambda":np.round([field_sq,cosmological],12).tolist(),
            "field_budget_interval":np.round(source_interval,12).tolist(),
            "effective_lambda_interval":np.round(lam_interval,12).tolist(),
            "five_point_holdouts_round_radial_stretched_tangential_stretched":holdouts,
            "same_geometry_visible_E_full_B_or_partial_B_and_hidden_field_squared":
                np.round([e,full_b,weak_b,residual],12).tolist()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    path=HERE/"results.json"
    if parser.parse_args().check:
        if path.read_bytes()!=raw:
            raise SystemExit("Changed electrovac budget or optical holdout.")
    else:
        path.write_bytes(raw)
    print("2297",sha256(raw).hexdigest()[:12])
