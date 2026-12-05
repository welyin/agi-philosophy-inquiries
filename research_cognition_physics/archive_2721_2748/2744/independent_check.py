"""Physically enumerate the two returning heat bits on the admitted material strip."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np


T=np.log(2.)
height=np.array([1.,3.,3.])


def gibbs(k):
    q=np.exp(-T*(k*k+k*height))
    return q/q.sum()


def entropy(q):
    return -q@np.log(q)


def collision(p, k, high):
    g=1/(1+np.exp(2*T*k))
    out=np.zeros(3)
    normal=0.
    for i in range(3):
        for bath in (0,1):
            chance=p[i]*(g if bath else 1-g)
            j,b=i,bath
            if i==0 and bath==1:
                j,b=high,0
            elif i==high and bath==0:
                j,b=0,1
            normal+=chance*(bath-b)*2*k
            out[j]+=chance
    assert np.isclose(normal,(out-p)@(k*k+k*height))
    return out,normal


def trial(n,m):
    arr=np.r_[np.linspace(0.,1.,n+1),np.linspace(1.,0.,n+1)[1:]]
    p=gibbs(0); baths=[]; work=0.
    for i,(k0,k) in enumerate(zip(arr,arr[1:])):
        work+=p@((k*k+k*height)-(k0*k0+k0*height))
        raw=0.
        for _ in range(m):
            for which in (1,2):
                p,flow=collision(p,k,which)
                raw+=flow
        assert .5*np.linalg.norm(gibbs(k)-p,1)<=(.75)**m+2e-14
        baths.append(raw)
    assert np.isclose(sum(baths)+work,0.)
    exact=-1/3
    bound=T/(2*n)+4*n*(.75)**m
    up,down=np.sum(baths[:n]),np.sum(baths[n:])
    assert abs(up-exact)<=bound and abs(down+exact)<=bound
    w=np.linspace(0,1,2*n)
    assert np.isclose(np.dot(w,baths)+np.dot(1-w,baths),sum(baths))
    # Route all stages using one binary register, keeping identical physical updates.
    q=np.array(baths)
    lower,upper=q[q<0].sum(),q[q>0].sum()
    if n<=4:
        set_all=[np.dot(r,q) for r in itertools.product([0,1],repeat=2*n)]
        assert np.isclose(min(set_all),lower) and np.isclose(max(set_all),upper)
    return {"steps_per_leg":n,"collision_cycles_at_stop":m,"outward_normal_heat":round(float(up),9),
            "return_instead_normal_heat":round(float(down),9),"finite_cycle_work":round(float(work),9),
            "indistinguishable_route_minimax_radius":round(float((upper-lower)/2),9)}


def run():
    assert np.isclose((entropy(gibbs(1))-entropy(gibbs(0)))/T,-1/3)
    return {"round":2744,"real_material_checks":[trial(n,m) for n,m in ((4,12),(12,16),(40,30))]}


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    raw=(json.dumps(run(),indent=2)+"\n").encode()
    dest=Path(__file__).with_name("independent_results.json")
    if args.check:
        assert raw==dest.read_bytes()
    else:
        dest.write_bytes(raw)
    print("2744 independent verified",hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
