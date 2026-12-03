"""Thermal and partner-resolved finite-time readouts from an eight-spin mediator."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent


def perm_matrix(n, left, right):
    words=np.arange(2**n)
    l=1<<(n-left-1)
    r=1<<(n-right-1)
    flipped=((words&l)!=0)!=((words&r)!=0)
    dest=np.where(flipped,words^(l|r),words)
    out=np.zeros((len(words),len(words)))
    out[dest,words]=1.
    return out


def initial_and_screen():
    n=6
    eye=np.eye(2**n)
    casimir=(3*n/4-n*(n-1)/4)*eye
    for l in range(n):
        for r in range(l):
            casimir+=perm_matrix(n,l,r)
    ps=eye.copy()
    for j in (1,2,3):
        ps=ps@(eye-casimir/(j*(j+1)))
    initial=np.zeros(64)
    for w in range(64):
        first, second=(w>>3).bit_count(),(w&7).bit_count()
        if first+second==3:
            initial[w]=(-1)**first/(2*math.comb(3,first))
    assert np.allclose(ps@initial,initial)
    q=ps-np.outer(initial,initial)
    assert np.isclose(np.trace(q),4) and np.allclose(q@q,q)
    return initial,q


def run():
    initial,q=initial_and_screen()
    eye=np.eye(256)
    plus=(np.eye(4)+perm_matrix(2,0,1))/2
    weights=np.array([1.,2.,4.,1.,3.,2.])
    h=sum(g*(.5*perm_matrix(8,r,6)-.25*eye) for r,g in enumerate(weights))
    singlet=np.array([0.,1.,-1.,0.])/math.sqrt(2)
    triplet=np.array([0.,1.,1.,0.])/math.sqrt(2)
    two=np.column_stack([np.kron(initial,b) for b in (singlet,triplet)])
    kept=np.array([w.bit_count()==4 for w in range(256)])
    assert abs(np.linalg.norm(two[kept,:])**2-2)<1e-12
    cent=(np.eye(3)-np.ones((3,3))/3)
    slope=(np.linalg.norm(cent@weights[:3])**2*np.linalg.norm(cent@weights[3:])**2/160)
    reports={}
    for delta in (0.,3.):
        full=h+delta*np.kron(np.eye(64),plus)
        small=full[np.ix_(kept,kept)]
        E,V=np.linalg.eigh(small)
        def propagated(time):
            chunks=V@(np.exp(-1j*time*E)[:,None]*(V.T@two[kept,:]))
            out=np.zeros((256,2),complex)
            out[kept]=chunks
            parts=[]
            for col,bus in enumerate((singlet,triplet)):
                arrived=q@out[:,col].reshape(64,4)
                v=arrived@bus
                assert np.linalg.norm(arrived-np.outer(v,bus))<1e-12
                parts.append(v)
            return parts

        for tt in (.002,.001):
            for v in propagated(tt):
                assert abs(np.vdot(v,v).real/5/tt**4/slope-1)<1e-4
        result=[]
        for tt in (.35,1.,2.):
            a,b=propagated(tt)
            ns,nt=float(np.vdot(a,a).real),float(np.vdot(b,b).real)
            c=np.vdot(a,b)
            if delta==0:
                assert np.linalg.norm(a-b)<1e-12
            p=.5
            denom=p*ns+(1-p)*nt
            aligned=(p**2*ns+(1-p)**2*nt+2*p*(1-p)*abs(c))/denom
            result.append({"time_hbar_per_g":tt,"true_color_and_six_hit_given_s":ns/5,
                "true_color_and_six_hit_given_t":nt/5,"triplet_fraction_at_hit_if_initial_half":(1-p)*nt/denom,
                "old_purification_fidelity_after_known_phase_if_half":min(1.,aligned),
                "conditional_target_multiplicity_ray_overlap":min(1.,abs(c)/math.sqrt(ns*nt))})
        reports[str(int(delta))]=result
    def rounded(o):
        if isinstance(o,dict):
            return {k:rounded(v) for k,v in o.items()}
        if isinstance(o,list):
            return [rounded(v) for v in o]
        if isinstance(o,(float,np.floating)):
            return float(f"{o:.10g}")
        return o
    return rounded(dict(one_active_bus_spin_zero_direct_links=True,couplings_in_g=list(weights),
                       early_all_color_ready_coefficient=slope,delta_over_g=reports))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    audit=p.parse_args().check
    serial=json.dumps(run(),sort_keys=True,indent=2)+"\n"
    path=HERE/"independent_results.json"
    if audit:
        assert json.loads(path.read_bytes())==json.loads(serial)
    else:
        path.write_bytes(serial.encode())
    print(hashlib.sha256(serial.encode()).hexdigest()[:12])
