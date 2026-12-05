"""Independent finite elastic events: generate in the center-of-momentum frame,
then reconstruct the unseen incident four-vector from the receiver alone."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def dot(p,q):
    return p[0]*q[0]-p[1:]@q[1:]


def recoil(M,E,pz,n):
    b=pz/(E+M)
    g=1/np.sqrt(1-b*b)
    old=np.array([M,0.,0.,0.])
    new=np.array([g*g*M*(1+b*b*n[2]),g*M*b*n[0],g*M*b*n[1],g*g*M*b*(n[2]+1)])
    assert np.isclose(dot(new,new),M*M)
    return new-old


def rows(Q):
    return np.column_stack((Q[:,0],-Q[:,1:]))


def unit(v):
    a=np.array(v,dtype=float)
    return a/np.linalg.norm(a)


def run():
    spec=json.loads(Path(__file__).with_name("inputs.json").read_text(encoding="utf8"))
    E,pz=spec["incident_energy_and_longitudinal_momentum"]
    Ms=spec["receiver_masses"]
    K=np.array([E,0.,0.,pz])
    dirs=[unit(x) for x in ([1,0,0],[0,1,0],[0,0,1])]
    Q=np.array([recoil(M,E,pz,n) for M in Ms for n in dirs])
    A=rows(Q)
    rhs=np.array([-M*v[0] for M in Ms for v in [recoil(M,E,pz,n) for n in dirs]])
    assert np.linalg.matrix_rank(A[:3])==3
    assert np.linalg.matrix_rank(A)==4
    result=np.linalg.lstsq(A,rhs,rcond=None)[0]
    assert np.allclose(K,result)
    M=Ms[0]
    b=pz/(M+E)
    massless_E=M*b/(1-b)
    for n in dirs+[unit([3,-4,2]),unit([1,6,-3]),unit([4,4,1])]:
        d=recoil(M,E,pz,n)
        assert np.allclose(d,recoil(M,massless_E,massless_E,n))
        assert np.isclose(dot(K-d,K-d),dot(K,K))
    v=unit([3,-4,2])
    hold=recoil(Ms[1],E,pz,v)
    assert np.isclose(dot(K-hold,K-hold),dot(K,K))
    cand=np.array([massless_E,0.,0.,massless_E])
    false=dot(cand,hold)+Ms[1]*hold[0]
    assert abs(false)>.1
    # Closed preloaded controller supplies Q. Test limiting physical inventories.
    vec=hold[1:]/np.linalg.norm(hold[1:])
    qnorm=np.linalg.norm(hold[1:])
    lower=(qnorm+hold[0])/2
    hidden_initial=lower*np.r_[1.,vec]
    hidden_final=hidden_initial-hold
    assert np.isclose(dot(hidden_initial,hidden_initial),0) and np.isclose(dot(hidden_final,hidden_final),0)
    stationary=qnorm+hold[0]
    rest=np.r_[stationary,[0.,0.,0.]]-hold
    assert np.isclose(dot(rest,rest),0) and rest[0]>0
    # Named L=8 and narrow positive z momentum; timestamp later than a massless cargo.
    flight=spec["clock_distance"]*E/pz
    return {"round":2756,"rank_one_mass":int(np.linalg.matrix_rank(A[:3])),
            "rank_two_masses":int(np.linalg.matrix_rank(A)),"sigma_min_two":round(float(np.linalg.svd(A,compute_uv=False)[-1]),9),
            "inferred_four_momentum":result.round(8).tolist(),
            "single_mass_same_sphere_massless_energy":round(massless_E,9),
            "independent_receiver_residual_for_massless_guess":round(float(false),9),
            "flight_times_massive_massless":[flight,spec["clock_distance"]],
            "preloaded_local_energy_min_unknown_momentum":round(float(lower),9),
            "preloaded_local_energy_min_zero_momentum":round(float(stationary),9)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    p=Path(__file__).with_name("results.json")
    if args.check:
        assert raw==p.read_bytes()
    else:
        p.write_bytes(raw)
    print("2756 verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
