"""A split fixed-charge two-rail auxiliary, before/after feed-forward."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def class_advantage(theta, a, b, phase):
    c,s=math.cos(theta),math.sin(theta)
    transverse=np.sqrt(np.maximum(0,1-a*a)*np.maximum(0,1-b*b))*np.cos(phase)
    return (np.maximum(abs(c*(a+b)),abs(s*transverse))
            + np.maximum(abs(c*(a-b)),abs(s*transverse)))/2


def compute():
    theta=math.pi/4
    p=.75
    c,s=math.cos(theta),math.sin(theta)
    opt=(1+max(c,s))/2
    U=np.array([[math.cos(theta/2),-math.sin(theta/2)],
                [math.sin(theta/2),math.cos(theta/2)]])
    P=U@np.diag([1,0])@U.T
    I=np.eye(2)
    Y=np.array([[0,-1j],[1j,0]])
    # Preparation basis is common encoded address; it has fixed onsite charge.
    x=np.diag(np.sqrt([p,1-p]))
    t0,t1=x@P.T@x,x@(I-P).T@x
    p0,p1=np.trace(t0),np.trace(t1)
    overlap=np.trace(t0@t1)/(p0*p1)
    assert abs(overlap-1/7)<1e-12
    inv=np.linalg.inv(x)
    witness=inv@(2*P-I).T@inv
    norm=np.linalg.norm(witness,ord=2)
    loss=2*(1-opt)/norm
    # Complete, blind, fixed binary projective analyzers. The grid and general
    # non-real azimuth only verify the analytic all-axis bound in the review.
    coord=np.linspace(-1,1,151)
    a,b=np.meshgrid(coord,coord)
    for angle in [0.0,.12,.47,theta,1.13,math.pi/2,2.26,math.pi]:
        margin=max(abs(math.cos(angle)),abs(math.sin(angle)))
        for phase in [0.0,.41,1.7,math.pi]:
            values=class_advantage(angle,a,b,phase)
            assert values.max()<=margin+1e-10
        extremal=max(class_advantage(angle,0.,0.,0.),class_advantage(angle,1.,1.,0.))
        assert abs(extremal-margin)<1e-12
    # One bit before the second interaction implements arbitrary logical effect.
    iso=np.array([[1,0],[0,0],[0,0],[0,1]])
    Z=np.diag([1.,-1.])
    examples=[P,.31*(I+.4*Y), .42*I]
    for effect in examples:
        joint=np.zeros((4,4),dtype=complex)
        for m in (0,1):
            row=np.array([1.,(-1.)**m])/math.sqrt(2)
            correction=I if m==0 else Z
            joint+=np.kron(np.outer(row,row),correction@effect@correction)
        assert np.allclose(iso.T@joint@iso,effect)
    gain=2*abs(s)*math.sqrt(p*(1-p))
    error=.1
    actual=(1-error)*P+error*Z@P@Z
    assert np.isclose(np.linalg.norm(x@(actual-P).T@x,ord="nuc"),gain*error)
    return {"round":2439,"input_business_population":p,"tilted_angle_rad":round(theta,10),
            "two_binary_analyzers_optimal_blind_success":round(opt,10),
            "minimum_failure":round(1-opt,10),
            "target_steering_probabilities":[round(float(v),10) for v in (p0,p1)],
            "conditional_pure_overlap_squared":round(float(overlap),10),
            "trusted_business_witness_operator_norm":round(float(norm),10),
            "steering_result_state_half_trace_distance_lower_bound":round(float(loss),10),
            "timely_message_cq_distance_per_error":round(gain,10),
            "timely_error_for_certified_improvement":round(float(loss/gain),10),
            "delivered_classical_bits_sufficient":1}


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    data=(json.dumps(compute(),ensure_ascii=False,indent=2)+"\n").encode()
    path=Path(__file__).with_name("independent_results.json")
    if args.check or path.exists():
        assert data==path.read_bytes()
    else:
        path.write_bytes(data)
    print("2439 independent",hashlib.sha256(data).hexdigest()[:12])
