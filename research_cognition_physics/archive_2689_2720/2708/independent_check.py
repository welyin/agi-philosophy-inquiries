"""Guard dynamics and a rank witness using only already calibrated ready-flag trials."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def normalized(x):
    return x/np.linalg.norm(x)


def first_crossing(fun,target,left,right):
    assert fun(left)>target and fun(right)<target
    for _ in range(70):
        mid=(left+right)/2
        if fun(mid)>target:
            left=mid
        else:
            right=mid
    return (left+right)/2


def rank_mod(m,prime=1009):
    denom=10000*m
    data=[(pow(4,-1,prime)+i*pow(denom,-1,prime)) % prime for i in range(1,m+1)]
    mat=[[pow(p,k,prime) for p in data] for k in range(m)]
    det=1
    for col in range(m):
        row=next(i for i in range(col,m) if mat[i][col])
        if row!=col:
            mat[row],mat[col]=mat[col],mat[row]
            det=-det
        pivot=mat[col][col]
        det=det*pivot % prime
        for i in range(col+1,m):
            mult=mat[i][col]*pow(pivot,-1,prime) % prime
            mat[i]=[(v-mult*u)%prime for v,u in zip(mat[i],mat[col])]
    return det


def compute():
    rng=np.random.default_rng(2708)
    c0=.9
    e1,e2=.05,.004
    bounds=(1+e2)/np.sqrt(1-e1*e1)-1
    target_error=0.
    measured_relative=0.
    near_speed=np.inf
    for _ in range(28):
        alpha,beta=rng.uniform(.01,.43,size=2)
        a=np.r_[np.cos(alpha),np.sin(alpha)*normalized(rng.normal(size=3))]
        b=np.r_[np.cos(beta),np.sin(beta)*normalized(rng.normal(size=3))]
        weight=rng.uniform(0,1)
        source=2*(weight*a+(1-weight)*b)
        r=np.linalg.norm(source)
        generator=np.zeros((5,5))
        generator[0,1:]=-source
        generator[1:,0]=source
        values,vectors=np.linalg.eigh(1j*generator)
        def clock_state(t):
            return (vectors@(np.exp(-1j*values*t)*vectors[0].conj())).real
        t=first_crossing(lambda time:clock_state(time)[0],0,0,np.pi/r)
        hit=clock_state(t)
        tau=first_crossing(lambda time:float(source@hit[1:])*np.cos(time),1,0,np.pi/2)
        target_error=max(target_error,np.linalg.norm(hit[1:]-source/r),abs(t-np.pi/(2*r)),
                         abs(np.cos(tau)-1/r))
        near_speed=min(near_speed,r*np.sin(tau))
        for threshold in [-e1,e1]:
            t=first_crossing(lambda time:clock_state(time)[0],threshold,0,np.pi/r)
            z=clock_state(t)[1:]
            new_scale=source@z
            for second in [-e2,e2]:
                tau=first_crossing(lambda time:new_scale*np.cos(time),1+second,0,np.pi/2)
                actual=r*np.cos(tau)
                measured_relative=max(measured_relative,abs(actual-1))
                assert abs(actual-(1+second)/np.sqrt(1-threshold**2))<1e-12
    assert target_error<1e-12 and abs(measured_relative-bounds)<1e-12
    assert near_speed>np.sqrt(4*c0*c0-1)
    ranks={str(m):rank_mod(m) for m in (5,10,17,26)}
    assert all(ranks.values())
    return {"round":2708,"independent_physical_source_pairs":28,"guard_state_error_12dp":round(float(target_error),12),
            "first_guard_offset":e1,"second_guard_offset":e2,"worst_relative_attenuation_error":round(float(measured_relative),10),
            "analytic_relative_bound":round(float(bounds),10),"second_guard_observed_minimum_speed":round(float(near_speed),9),
            "flag_only_rank_certificates_mod_1009":ranks,"ambient_dimensions_excluded_by_rank26":[1,2,3,4,5]}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    path=Path(__file__).with_name("independent_results.json")
    result=compute()
    if check:
        assert json.loads(path.read_text(encoding="utf-8"))==result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2708 independent PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
