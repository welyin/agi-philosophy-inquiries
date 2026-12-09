"""Resolve the elastic and relative link-phase responses of a blocked, six-orbital relay."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent


def calc():
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    theta=json.loads((HERE/cfg["calibrated_band"]).read_bytes())[-1]["root"]["angle"]
    D=cfg["relay_energy"]
    v0=cfg["middle_hop"]
    gain=cfg["positive_arm_at_zero_probe_energy"]
    couplings=np.sqrt((D**2-v0**2)/v0 * np.array([gain+np.sin(theta),gain]))
    u0=np.log1p(np.log(couplings[1]/couplings[0])*cfg["decay_length"])

    def h(u, phi, bias=0.):
        s=np.expm1(u)/cfg["decay_length"]
        H=np.diag(np.array([bias/2,D,D,D,D,-bias/2],complex))
        for rail, phase in enumerate((-1, np.exp(1j*phi))):
            lo=1+2*rail
            t=couplings[rail]*np.exp(-(1+rail)*s)
            for a,b,value in ((0,lo,t),(lo,lo+1,v0*np.exp(-s)*phase),(lo+1,5,t)):
                H[a,b]=value
                H[b,a]=value.conjugate()
        return H

    e,U=np.linalg.eigh(h(u0,0))
    assert abs(e[1]-e[0])<1e-12
    low=U[:,:2]
    delta=1e-5
    traceless=[]
    for plus,minus in ((h(u0+delta,0),h(u0-delta,0)),(h(u0,delta),h(u0,-delta))):
        op=low.conj().T@((plus-minus)/(2*delta))@low
        traceless.append(op-np.trace(op)*np.eye(2)/2)
    strengths=[float(np.linalg.norm(op,2)) for op in traceless]
    orthogonal=float(np.trace(traceless[0]@traceless[1]).real/2)
    assert abs(orthogonal)<1e-11 and min(strengths)>.05
    parity=np.eye(6)[[5,2,1,4,3,0]]
    assert np.linalg.norm(parity@h(u0+.01,.35).conj()@parity-h(u0+.01,.35))<1e-12

    def loop(cu, radius, bias, samples):
        angles=np.arange(samples)*2*np.pi/samples
        previous=None
        product=1+0j
        minimum=np.inf
        max_ad=0.
        for angle in angles:
            u=cu+radius*np.cos(angle)
            phi=radius*strengths[0]/strengths[1]*np.sin(angle)
            e,vec=np.linalg.eigh(h(u,phi,bias))
            state=vec[:,0]
            minimum=min(minimum,e[1]-e[0])
            # Bound the slow-drive scale by actual matrix elements to all other modes.
            def along(a):
                return h(cu+radius*np.cos(a),radius*strengths[0]/strengths[1]*np.sin(a),bias)
            dh=(along(angle+delta)-along(angle-delta))/(2*delta)
            ratios=abs(vec[:,1:].conj().T@dh@state)/(e[1:]-e[0])**2
            max_ad=max(max_ad,max(ratios))
            if previous is None:
                first=state
            else:
                product *= np.vdot(previous,state)
            previous=state
        product*=np.vdot(previous,first)
        return dict(gap=float(minimum), overlap_modulus=float(abs(product)),
                    berry_abs_over_pi=float(abs(np.angle(product))/np.pi),
                    max_adiabatic_matrix_element_over_gap_squared=float(max_ad))

    tests=[]
    for name,cu,r,bias in (("linked",u0,.01,0.),("unlinked",u0+.03,.01,0.),
                           ("biased",u0,.01,.05)):
        a,b=(loop(cu,r,bias,n) for n in (128,512))
        assert abs(a["berry_abs_over_pi"]-b["berry_abs_over_pi"])<1e-4
        if name=="linked": assert abs(b["berry_abs_over_pi"]-1)<1e-11
        if name=="unlinked": assert b["berry_abs_over_pi"]<1e-11
        tests.append(dict(path=name, data=b))
    return dict(dark_u=u0, lowest_doublet=e[:2].tolist(), slopes=strengths, overlap_of_projected_slopes=orthogonal,
                maximum_dynamic_clock_demand_is_for_unit_angular_rate=True, loops=tests)


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    if isinstance(a,(str,bool)):
        return a==b
    return np.isclose(a,b,rtol=1e-7,atol=2e-10)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    result=calc()
    path=HERE/"independent_results.json"
    if p.parse_args().check:
        assert same(result,json.loads(path.read_bytes()))
    else:
        with path.open("x",encoding="utf8") as out:
            out.write(json.dumps(result,indent=2)+"\n")
    print("isolated charged relay, force and phase verified")
