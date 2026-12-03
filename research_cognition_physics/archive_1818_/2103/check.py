"""Relative handedness from ranges, paired tree contacts, and fixed-yield filtering."""
import argparse
import hashlib
import json
from math import cos, sin, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
SIGMA = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]])


def recover_cross_frame(left, right, lengths):
    sq = np.sum((left[:,None,:]-right[None,:,:])**2, axis=2)
    return -(sq[1:,1:]-sq[1:,:1]-sq[:1,1:]+sq[0,0])/(2*np.prod(lengths))


def two_holders(cfg, alpha):
    z,y=cfg["relative_z_y_rotation_radians"]
    rz=np.array([[cos(z),-sin(z),0],[sin(z),cos(z),0],[0,0,1]])
    ry=np.array([[cos(y),0,sin(y)],[0,1,0],[-sin(y),0,cos(y)]])
    left_length,right_length=cfg["tripod_arm_lengths"]
    # Columns of the three-birth map in the two double-rail logical codes.
    tree=np.eye(4)[:,[1,2]]
    psi=tree@np.array([1.,-1.])/sqrt(2)
    rows=[]
    s=1/(1+abs(alpha))
    for lsign,rsign in [(1,1),(1,-1),(-1,-1)]:
        L=lsign*np.eye(3)
        R=rsign*(rz@ry)
        G=recover_cross_frame(np.vstack(([0,0,0],left_length*L)),
                              cfg["right_origin_length_units"]+np.vstack(([0,0,0],right_length*R)),
                              (left_length,right_length))
        np.testing.assert_allclose(G,L@R.T,atol=5e-15)
        h=int(np.sign(np.linalg.det(G)))
        assert h==lsign*rsign
        raw=score=0.
        for i in range(3):
            for j in range(3):
                for a in (-1,1):
                    for b in (-1,1):
                        g=a*b*G[i,j]
                        El=s*(I+alpha*lsign*a*np.tensordot(L[i],SIGMA,axes=1))/6
                        Er=s*(I+alpha*rsign*b*np.tensordot(R[j],SIGMA,axes=1))/6
                        prob=float(np.vdot(psi,np.kron(El,Er)@psi).real)
                        assert abs(prob-s*s*(1-alpha**2*h*g)/36)<2e-16
                        raw+=prob
                        score+=g*prob
        assert abs(raw-s*s)<1e-14 and abs(h*score/raw+alpha**2/3)<1e-14
        rows.append(dict(hands=[lsign,rsign],relative_sign=h,double_gate_success=raw,
                         mean_raw_dot_given_success=score/raw,corrected_mean=h*score/raw))
    return rows


def visibility(p,eta,r):
    m=min(p,1-p)
    if r<=2*m:
        return eta
    return 2*eta*sqrt(max(0.,m*(r-m)))/r


def operating_point(p,eta,goal):
    m=min(p,1-p)
    rho=np.array([[p,eta*sqrt(p*(1-p))],[eta*sqrt(p*(1-p)),1-p]])
    X=SIGMA[0].real
    for r in np.linspace(.01,1,100):
        v=min(1-p,max(r-p,r/2))
        u=r-v
        F=np.diag(np.sqrt(np.clip([u/p,v/(1-p)],0,1)))
        part=F@rho@F
        assert abs(np.trace(part)-r)<1e-14
        assert abs(np.trace(part@X)/r-visibility(p,eta,r))<1e-14
    base=visibility(p,eta,1)
    if eta<goal:
        return dict(p_even=p,eta=eta,unfiltered_visibility=base,max_ready_yield=0)
    r=1. if base>=goal else 2*m/(1-sqrt(1-(goal/eta)**2))
    v=visibility(p,eta,r)
    native=goal/v
    raw=r/(1+native)
    assert abs(native*v-goal)<1e-13 and native<=1+1e-12
    # Distinct Kraus operators remain noncollinear when both signs are present.
    K=np.diag(np.sqrt([1+native,1-native if native<=1 else 0.]))
    A,B=K.reshape(4),(X@K@X).reshape(4)
    choi=(1+v)/2*np.outer(A,A)+(1-v)/2*np.outer(B,B)
    return dict(p_even=p,eta=eta,unfiltered_visibility=base,optimal_prefilter_yield=r,
                native_abs_alpha=native,max_ready_yield=raw,
                angular_optimum_fixed_direction_Choi_rank=int(np.linalg.matrix_rank(choi,tol=1e-11)),
                exact_pure_target_yield_in_controlled_sign_family=(2*m/(1+goal) if eta==1 else 0.))


def clean(v):
    if isinstance(v,dict): return {k:clean(w) for k,w in v.items()}
    if isinstance(v,list): return [clean(w) for w in v]
    if isinstance(v,(float,np.floating)): return float(format(v,".10g"))
    return v


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg=json.loads((HERE/"inputs.json").read_bytes())
    native=json.loads((HERE/cfg["contact"]).read_bytes())
    alpha=native["Xi_minus"]["alpha"][0]
    predecessor=json.loads((HERE/cfg["contact_results"]).read_bytes())
    assert abs(1/(1+abs(alpha))-predecessor["retained_per_loaded_round"])<1e-9
    answer=clean(dict(angular_target_abs_alpha=abs(alpha),paired_source=two_holders(cfg,alpha),
                      receipt_limits=[operating_point(p,eta,abs(alpha))
                                      for p,eta in cfg["reference_examples_even_probability_visibility"]]))
    raw=(json.dumps(answer,sort_keys=True,indent=2)+"\n").encode()
    dst=HERE/"results.json"
    if parser.parse_args().check:
        assert json.loads(dst.read_bytes())==answer,"Stored results differ"
    else:
        dst.write_bytes(raw)
    print(hashlib.sha256(raw).hexdigest()[:12])


if __name__=="__main__":
    main()
