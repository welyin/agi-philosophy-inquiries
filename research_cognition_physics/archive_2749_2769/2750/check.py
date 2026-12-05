"""Gauge-preserving matter exchange, energy bank and entropy derivative."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
S=json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
TOL=1e-10


def gauge_words():
    sectors=[]
    for raw in itertools.product(range(2),repeat=9):
        a,b,c,d,e,f,flux,left,right=raw
        gauss=(a^b,b^c,d^e,e^f,a^c^flux^left,d^f^flux^right)
        if not any(gauss):
            assert a==b==c and d==e==f and flux==left==right
            sectors.append((flux,a,d))
    assert len(sectors)==8
    return sectors


def entropy(rho):
    ev=np.linalg.eigvalsh(rho)
    assert ev.min()>0
    return -np.dot(ev,np.log(ev))


def matrix_log(rho):
    ev,v=np.linalg.eigh(rho)
    return (v*np.log(ev))@v.conj().T


def conditional(rho):
    as_tensor=rho.reshape(2,2,2,2)
    l=np.trace(as_tensor,axis1=1,axis2=3)
    r=np.trace(as_tensor,axis1=0,axis2=2)
    return np.kron(l,r),entropy(l)+entropy(r)-entropy(rho)


def gibbs(h,beta):
    ev,v=np.linalg.eigh(h)
    ex=np.exp(-beta*(ev-ev.min()))
    return (v*(ex/ex.sum()))@v.conj().T


def derivative(blocks,weights):
    def info(s):
        out=0.
        for p,rho in zip(weights,blocks):
            mu,init=conditional(rho)
            interp=(1-p*s)*rho+p*s*mu
            out+=p*(init+entropy(rho)-entropy(interp))
        return out
    step=1e-4
    first=(info(0)-info(step))/step
    second=(info(0)-info(step/2))/(step/2)
    return 2*second-first


def classical():
    words=gauge_words()
    weights=np.array(S["center_frequencies"])
    jtab=S["interactions"]
    beta=S["temperature_inverse"]
    def energy(q,x,y):
        return S["sector_offsets"][q]+S["left_cost"]*x+S["right_cost"]*y+jtab[q]*x*y
    energy_tables=[np.diag([energy(q,x,y) for x,y in itertools.product(range(2),repeat=2)])
                   for q in [0,1]]
    states=[gibbs(h,beta) for h in energy_tables]
    def prob(q,x,y):
        return weights[q]*states[q][2*x+y,2*x+y].real
    wmean=0.
    shifts={}
    rows=np.zeros((2,4))
    bank=S["initial_battery_position"]
    height=S["battery_levels"]
    for u,v in itertools.product(words,repeat=2):
        q,x,y=u
        q2,other_x,other_y=v
        mass=prob(*u)*prob(*v)
        if q==q2:
            uout=(q,other_x,y)
            vout=(q,x,other_y)
        else:
            uout,vout=u,v
        paid=energy(*uout)+energy(*vout)-energy(*u)-energy(*v)
        assert paid==(jtab[q]*(other_x-x)*(y-other_y) if q==q2 else 0)
        assert uout in words and vout in words and 0<=bank-paid<height
        assert energy(*u)+energy(*v)+bank==energy(*uout)+energy(*vout)+bank-paid
        rows[q,2*uout[1]+uout[2]]+=mass
        shifts[paid]=shifts.get(paid,0.)+mass
        wmean+=mass*paid
    jdiv=0.
    for q,(rho,p) in enumerate(zip(states,weights)):
        mu,_=conditional(rho)
        assert np.max(abs(rows[q]-p*((1-p)*rho+p*mu).diagonal()))<TOL
        jdiv+=p*p*np.trace((rho-mu)@(matrix_log(rho)-matrix_log(mu))).real
    assert abs(beta*wmean/2-jdiv)<TOL
    assert abs(derivative(states,weights)-jdiv)<1e-8
    assert abs(sum(shifts.values())-1)<TOL
    return {"legal_gauss_words":len(words),"two_copy_words":len(words)**2,
            "paid_energy_probabilities":{str(k):round(float(v),9) for k,v in sorted(shifts.items())},
            "mean_paid_energy":round(float(wmean),9),"entropy_gluing_slope":round(float(jdiv),9)}


def quantum():
    x=np.array([[0,1],[1,0]],complex)
    y=np.array([[0,-1j],[1j,0]],complex)
    z=np.diag([1.,-1.])
    h=.74*np.kron(x,y)+.30*np.kron(z,x)+.23*np.kron(x,np.eye(2))+.47*np.kron(np.eye(2),z)
    beta=S["temperature_inverse"]
    rho=gibbs(h,beta)
    mu,_=conditional(rho)
    assert np.linalg.norm(rho@mu-mu@rho)>1e-3
    # Actual two-copy unitary on A1,C1,A2,C2 instead of constructing output marginals.
    joint=np.kron(rho,rho).reshape((2,)*8)
    moved=joint.transpose(2,1,0,3,6,5,4,7).reshape(16,16)
    htot=np.kron(h,np.eye(4))+np.kron(np.eye(4),h)
    work=np.trace(htot@(moved-joint.reshape(16,16))).real
    slope=derivative([rho],[1.])
    assert abs(beta*work/2-slope)<1e-8
    return {"noncommuting_mean_work":round(float(work),9),"predicted_slope":round(float(beta*work/2),9)}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    options=parser.parse_args()
    data=(json.dumps({"round":2750,"electric_link":classical(),"operator_test":quantum()},indent=2)+"\n").encode()
    dest=HERE/"results.json"
    if options.check:
        assert dest.read_bytes()==data
    else:
        with dest.open("xb") as out:
            out.write(data)
    print("2750 verified",hashlib.sha256(data).hexdigest()[:12])


if __name__=="__main__":
    main()
