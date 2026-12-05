"""Check the equilibrium response directly from two different real spring matrices."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
GAP=.81
C=1.13
M,NX,NY=5,6,5
X,Y=5.3,4.7


def bands(length,neumann):
    incidence=np.diff(np.eye(M),axis=0)
    spring=(incidence.T@incidence if neumann else incidence@incidence.T)*(C*M/length)**2
    normal=np.maximum(np.linalg.eigvalsh(spring),0.)
    def lateral(n,width):
        diff=np.eye(n)-np.roll(np.eye(n),1,axis=0)
        return (C*n/width)**2*np.maximum(np.linalg.eigvalsh(diff.T@diff),0)
    wx=lateral(NX,X)
    wy=lateral(NY,Y)
    omega=np.sqrt(GAP**2+normal[:,None,None]+wx[None,:,None]+wy[None,None,:])
    return omega,normal[:,None,None]


def state(length,temp,neumann):
    omega,normal=bands(length,neumann)
    occ=1/np.expm1(omega/temp)
    f=temp*np.log(-np.expm1(-omega/temp)).sum()
    entropy=(omega*occ).sum()/temp-f/temp
    capacity=((omega/temp)**2*occ*(1+occ)).sum()
    force=(occ*normal/(length*omega)).sum()
    return np.array([f,entropy,capacity,force])


def adiabatic_force(length,target_entropy,neumann):
    lo,hi=.1,4.
    for _ in range(54):
        temp=(lo+hi)/2
        if state(length,temp,neumann)[1]<target_entropy:
            lo=temp
        else:
            hi=temp
    return state(length,(lo+hi)/2,neumann)[3]


def continuum(temp):
    start=GAP/temp
    x=np.linspace(start,start+40,100001)
    rate=x*(x/np.expm1(x)-np.log(-np.expm1(-x)))
    integral=np.sum((rate[1:]+rate[:-1])*np.diff(x)/2)*temp**2
    k=np.arange(1,151,dtype=float)
    series=np.sum(np.exp(-k*start)*(GAP**2/k+3*GAP*temp/k**2+3*temp**2/k**3))
    assert abs(integral-series)<1e-8*max(1,series)
    return series/(2*np.pi*C*C)


def evaluate():
    length,temp=2.2,.96
    dl=1e-4
    dt=1e-4
    normal_diff=0.
    for l in [1.4,2.2,2.75,4.1]:
        for t in [.4,.96,1.7,2.3]:
            normal_diff=max(normal_diff,abs(state(l,t,True)[3]-state(l,t,False)[3]))
    assert normal_diff<1e-12
    sd,sn=state(length,temp,False),state(length,temp,True)
    slopes=[]
    for state_type,entropy in [(False,sd[1]),(True,sn[1])]:
        slopes.append((adiabatic_force(length+dl,entropy,state_type)-adiabatic_force(length-dl,entropy,state_type))/(2*dl))
    thermal_grad=(state(length,temp+dt,False)[3]-state(length,temp-dt,False)[3])/(2*dt)
    expected=temp*thermal_grad**2*(1/sd[2]-1/sn[2])
    assert abs(slopes[1]-slopes[0]-expected)<3e-7
    assert expected>0 and sn[2]>sd[2]
    return {"round":2757,"paired_temperatures_and_lengths_checked":16,"force_match_better_than":1e-12,
            "two_isentropic_slopes_D_N":np.round(slopes,8).tolist(),
            "positive_isentropic_normal_stiffness_difference":round(float(expected),8),
            "difference_in_heat_capacity":round(float(sn[2]-sd[2]),8),
            "continuum_extra_sheet_entropy_density":{str(t):round(continuum(t),9) for t in [.2,.7,1.4]}}


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    raw=(json.dumps(evaluate(),indent=2)+"\n").encode()
    out=HERE/"independent_results.json"
    if args.check:
        assert out.read_bytes()==raw
    else:
        out.write_bytes(raw)
    print("2757 independent verified",hashlib.sha256(raw).hexdigest()[:12])
