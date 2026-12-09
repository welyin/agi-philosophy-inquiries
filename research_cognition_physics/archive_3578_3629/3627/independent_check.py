"""Matched reciprocal passive guide with a finite, delayed, hidden return lane."""
import json
import math
import sys
from pathlib import Path

import numpy as np


D=3
R=math.sqrt((math.sqrt(5)-1)/2)
ALPHA=.37
TV=1.
EXTRA=.35


def rot(theta,phase):
    c,s=np.cos(theta),np.sin(theta)
    return np.array([[c,-s*np.exp(-1j*phase)],[s*np.exp(1j*phase),c]])


A=rot(.31,.22)
B=rot(-.47,.61)
P=np.diag([R,np.exp(1j*ALPHA)])


def cell(sign,omega):
    c=math.sqrt(1-R*R)
    U=np.zeros((D+2,D+2),complex)
    U[:2,:2]=P
    U[0,-1]=-sign*c
    U[2,0]=c
    U[2,-1]=sign*R
    for j in range(3,D+2):
        U[j,j-1]=1.
    return np.diag(np.exp(1j*omega*np.array([TV]*2+[TV+EXTRA]*D))) @ U


def visible(n,sign,omega):
    U=cell(sign,omega)
    return B@np.linalg.matrix_power(U,n)[:2,:2]@A


def compute():
    errors=[]
    rows=[]
    for w in [0.,.19,1.37]:
        for s in [1,-1]:
            u=cell(s,w)
            z=np.zeros_like(u)
            two=np.block([[z,u.T],[u,z]])
            np.testing.assert_allclose(two,two.T,atol=2e-15)
            np.testing.assert_allclose(two.conj().T@two,np.eye(2*(D+2)),atol=2e-15)
            for n in range(D+1):
                predicted=B@np.linalg.matrix_power(P*np.exp(1j*w*TV),n)@A
                errors.append(float(np.max(abs(visible(n,s,w)-predicted))))
            actual=visible(D+1,s,w)
            delayed=P.copy()*0
            delayed[0,0]=-s*(1-R**2)*np.exp(1j*w*D*EXTRA)
            expected=B@(np.linalg.matrix_power(P,D+1)+delayed)@A*np.exp(1j*(D+1)*w*TV)
            np.testing.assert_allclose(actual,expected,atol=3e-15)
        if w==0.:
            x=A.conj().T[:,0]
            for s in [1,-1]:
                for n in range(D+2):
                    incoming=np.r_[A@x,np.zeros(D)]
                    out=np.linalg.matrix_power(cell(s,w),n) @ incoming
                    rows.append({"return_sign":s,"cells":n,
                                 "visible_energy_fraction":float(np.linalg.norm(out[:2])**2),
                                 "hidden_lane_fractions":(abs(out[2:])**2).tolist()})
                    assert abs(np.linalg.norm(out)-1)<1e-13
    assert max(errors)<2e-14
    powers=[]
    nodes,weights=np.polynomial.hermite.hermgauss(64)
    for width in [.18,1.,2.2]:
        overlap=math.exp(-.5*(D*EXTRA*width)**2)
        row={}
        for sign,label in [(1,"plus"),(-1,"minus")]:
            f=0.
            for z,wt in zip(nodes,weights):
                u=visible(D+1,sign,math.sqrt(2)*width*z)@A.conj().T[:,0]
                f+=wt*np.linalg.norm(u)**2/math.sqrt(math.pi)
            np.testing.assert_allclose(f,2*(1-R**2)**2*(1-sign*overlap),atol=2e-14)
            row[label]=float(f)
        powers.append({"rms_bandwidth":width,"packet_overlap":overlap,"visible_fractions":row})
    return {"hidden_lanes":D,"r":R,"prompt_delay":(D+1)*TV,"echo_delay":(D+1)*TV+D*EXTRA,
            "short_length_matrix_error":max(errors),"calibrated_length_4_prediction":R**8,
            "sign_separation_operator_norm":float(np.linalg.norm(visible(4,1,0)-visible(4,-1,0),ord=2)),
            "carrier_energy_ledger":rows,"pulse_results":powers}


def equal(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return bool(np.isclose(a,b,atol=2e-12,rtol=2e-12))


if __name__=="__main__":
    out=Path(__file__).with_name("independent_results.json")
    d=compute()
    if "--check" in sys.argv:
        assert equal(d,json.loads(out.read_text(encoding="utf-8")))
        print("3627 independent OK: matched reciprocal cell, hidden inventory, exact short channels and pulse echo")
    else:
        out.write_text(json.dumps(d,indent=2)+"\n",encoding="utf-8")
