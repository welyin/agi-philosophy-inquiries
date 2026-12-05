"""Original receipt probabilities, projective stabilizers, and tetrahedral control."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def unit(x):
    return x/np.linalg.norm(x)


def projector(q):
    return np.outer(q,q)


def multiply(q,r):
    w,u=q[0],q[1:]
    z,v=r[0],r[1:]
    return np.r_[w*z-u@v,w*v+z*u+np.cross(u,v)]


def inverse(q):
    return q*np.array([1,-1,-1,-1])


def expq(v):
    t=np.linalg.norm(v)
    if t==0:
        return np.array([1.,0,0,0])
    return np.r_[np.cos(t),np.sin(t)*v/t]


def logq(q):
    if q[0]<0:
        q=-q
    t=np.linalg.norm(q[1:])
    if t==0:
        return np.zeros(3)
    return np.arctan2(t,q[0])*q[1:]/t


def midpoint(q,r):
    return unit(q+(r if q@r>=0 else -r))


def distorted(q,r):
    v=logq(multiply(inverse(q),r))
    x,y,z=v
    return multiply(midpoint(q,r),expq(.8*np.array([y*z,z*x,x*y])))


def reconstruct(q):
    diagonal=q*q
    out=np.diag(diagonal)
    for i in range(4):
        for j in range(i):
            paired_read=((q[i]+q[j])/np.sqrt(2))**2
            out[i,j]=out[j,i]=paired_read-(diagonal[i]+diagonal[j])/2
    return out


def compute():
    rng=np.random.default_rng(2707)
    rotations=[]
    cycle=np.eye(3)[[1,2,0]]
    for perm in [np.eye(3),cycle,cycle@cycle]:
        for x,y in [(1,1),(-1,1),(1,-1),(-1,-1)]:
            rotations.append(np.diag([x,y,x*y])@perm)
    assert len({tuple(mat.flat) for mat in rotations})==12
    assert any(not np.allclose(a@b,b@a) for a in rotations for b in rotations)
    maxima={"projective_reconstruction":0.,"metric":0.,"normal_plane_stabilizer":0.,
            "pair_swap":0.,"distorted_tetrahedral_covariance":0.,"distorted_left_covariance":0.,
            "distorted_symmetry":0.}
    gap=0.
    for _ in range(32):
        a=expq(.12*unit(rng.normal(size=3)))
        b=expq(.2*unit(rng.normal(size=3)))
        midpoint_ray=midpoint(a,b)
        long_ray=unit(a-b)
        complement=np.linalg.svd(np.vstack([a,b]),full_matrices=True)[2][2:].T
        frame=np.column_stack([midpoint_ray,long_ray,complement])
        angle=.83
        normal_rotation=np.diag([1.,1.,1.,1.])
        normal_rotation[2:,2:]=[[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]]
        rotation=frame@normal_rotation@frame.T
        swap=frame@np.diag([1.,-1,1,-1])@frame.T
        assert np.allclose(np.linalg.det(swap),1.) and np.allclose(np.linalg.det(rotation),1.)
        maxima["normal_plane_stabilizer"]=max(maxima["normal_plane_stabilizer"],
                                              np.linalg.norm(rotation@a-a),np.linalg.norm(rotation@b-b))
        maxima["pair_swap"]=max(maxima["pair_swap"],np.linalg.norm(swap@a-b),np.linalg.norm(swap@b-a))
        assert abs(midpoint_ray@long_ray)<1e-12
        assert np.arccos(abs(midpoint_ray[0]))<np.pi/8 and np.arccos(abs(long_ray[0]))>np.pi/4

        ortho=np.linalg.qr(rng.normal(size=(4,4)))[0]
        x,y=ortho@a,ortho@b
        maxima["projective_reconstruction"]=max(maxima["projective_reconstruction"],
                                                 np.linalg.norm(reconstruct(x)-projector(x)))
        maxima["metric"]=max(maxima["metric"],abs((x@y)**2-(a@b)**2))
        crafted=distorted(a,b)
        gap=max(gap,np.linalg.norm(projector(crafted)-projector(midpoint_ray)))
        maxima["distorted_symmetry"]=max(maxima["distorted_symmetry"],np.linalg.norm(crafted-distorted(b,a)))
        left=unit(rng.normal(size=4))
        moved=distorted(multiply(left,a),multiply(left,b))
        maxima["distorted_left_covariance"]=max(maxima["distorted_left_covariance"],
                                                np.linalg.norm(projector(moved)-projector(multiply(left,crafted))))
        for turn in rotations:
            def apply(x):
                return np.r_[x[0],turn@x[1:]]
            err=np.linalg.norm(projector(distorted(apply(a),apply(b)))-projector(apply(crafted)))
            maxima["distorted_tetrahedral_covariance"]=max(maxima["distorted_tetrahedral_covariance"],err)
    v=np.array([0.,0.,1.])
    w=unit(np.array([.7,-.2,.4]))
    w2=np.array([-w[1],w[0],w[2]])
    tangent=np.linalg.det(np.column_stack([v,w,w2]))
    assert tangent>.1 and gap>.015 and max(maxima.values())<1e-12
    return {"round":2707,"finite_projective_pairs":32,"tetrahedral_elements":12,
            "three_circle_tangent_determinant":round(float(tangent),10),
            "discrete_isotropy_nonmidpoint_projector_frobenius_gap":round(float(gap),10),
            "errors_12dp":{k:round(float(v),12) for k,v in maxima.items()}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    path=Path(__file__).with_name("results.json")
    result=compute()
    if check:
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2707 verified",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
