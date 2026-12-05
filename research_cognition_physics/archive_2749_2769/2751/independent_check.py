"""Independent event intersection and integrated stress checks in a reflecting box."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def wall_x(u,L):
    return L-abs(np.remainder(u,4*L)-2*L)


def direction(u,L):
    return np.where(np.remainder(u,4*L)<2*L,1,-1)


def solve_time(q,L,b):
    lo=np.full_like(q,-L)
    hi=np.full_like(q,L)
    for _ in range(54):
        mid=(lo+hi)/2
        left=mid-b*wall_x(q+mid,L)<0
        lo=np.where(left,mid,lo)
        hi=np.where(left,hi,mid)
    return (lo+hi)/2


def experiment(b,speed,data):
    N=data["phase_grid"]
    L=data["half_length"]
    pair_energy=data["paired_energy"]
    qs=(np.arange(N)+data["phase_offset"])*4*L/N
    tilted=np.zeros(N)
    impulses=np.zeros(N)
    for q in (qs,qs+2*L):
        t=solve_time(q,L,b)
        u=q+t
        assert np.max(abs(t-b*wall_x(u,L)))<1e-13
        tilted+=direction(u,L)*pair_energy/2
        # Count actual interior reflection times rather than computing a momentum difference.
        for j in range(-1,6):
            t_hit=2*j*L-q
            forward=(0<t_hit)&(t_hit<t)
            backward=(t<t_hit)&(t_hit<0)
            impulses+=pair_energy*(-1.)**(j+1)*(forward.astype(int)-backward.astype(int))
    assert np.allclose(tilted+impulses,0)
    gamma=1/np.sqrt(1-speed**2)
    observer_energy=gamma*(pair_energy-b*tilted)
    assert abs(observer_energy.mean()-gamma*pair_energy*(1+b*b)) <= 4*gamma*pair_energy*abs(b)/N+1e-12
    return [round(float(observer_energy.mean()),9),round(float(impulses.mean()),9)]


def run():
    data=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    v=data["boost_speed"]
    parallel=experiment(v,v,data)
    cross=experiment(0,v,data)
    angles=np.array(data["stress_directions"],float)
    angles/=np.linalg.norm(angles,axis=1)[:,None]
    dyads=np.einsum("ai,aj->aij",angles,angles)
    assert np.linalg.matrix_rank(dyads.reshape(6,9))==6
    train=np.delete(dyads,4,axis=0)
    K=np.zeros((3,3))
    K[0,2]=K[2,0]=.16
    first=np.eye(3)+K
    second=np.eye(3)-K
    assert np.linalg.eigvalsh(first)[0]>0 and np.linalg.eigvalsh(second)[0]>0
    assert np.allclose(np.einsum("aij,ij->a",train,first-second),0)
    held=np.einsum("ij,ij->",dyads[4],first-second)
    return {"round":2751,"axial_observer_energy_and_wall_impulse":parallel,
            "transverse_observer_energy_and_wall_impulse":cross,
            "minimax_from_rest_only":round((parallel[0]-cross[0])/2,9),
            "five_views_agree_but_sixth_q_difference":round(float(held),9)}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    target=HERE/"independent_results.json"
    if args.check:
        assert target.read_bytes()==payload
    else:
        target.write_bytes(payload)
    print("2751 independent",hashlib.sha256(payload).hexdigest()[:12])
