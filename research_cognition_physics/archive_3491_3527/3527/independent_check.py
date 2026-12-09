"""Hydrogen 1s, compensation of the rank-2 part of the diamagnetic operator in a finite field."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/"independent_inputs.json").read_bytes())


def laguerre(x,alpha,n):
    p=np.ones((len(x),n))
    if n>1:
        p[:,1]=1+alpha-x
    for k in range(2,n):
        p[:,k]=((2*k-1+alpha-x)*p[:,k-1]-(k-1+alpha)*p[:,k-2])/k
    return p


def matrices(lmax,n):
    x,w=np.polynomial.laguerre.laggauss(66)
    r=x/2
    wr=w*r*r/2
    z,wa=np.polynomial.legendre.leggauss(20)
    orders=np.arange(0,lmax+1,2)
    ang=np.polynomial.legendre.legvander(z,lmax)[:,orders]*np.sqrt((2*orders+1)/2)
    qang=ang.T@((wa*(3*z*z-1)/2)[:,None]*ang)
    dim=n*len(orders)
    H=np.zeros((dim,dim))
    S=np.zeros_like(H)
    Q=np.zeros_like(H)
    radial=[]
    for j,l0 in enumerate(orders):
        l=int(l0)
        alpha=2*l+2
        normal=np.array([math.sqrt(2.**(2*l+3)*math.factorial(k)/math.factorial(k+2*l+2)) for k in range(n)])
        L=laguerre(x,alpha,n)
        R=r[:,None]**l*L*normal
        Rt=(l/r-1)[:,None]*R
        Rt[:,1:]-=2*r[:,None]**l*laguerre(x,alpha+1,n-1)*normal[1:]
        assert np.max(abs(R.T@(wr[:,None]*R)-np.eye(n)))<2e-11
        sl=slice(j*n,(j+1)*n)
        H[sl,sl]=Rt.T@((wr/2)[:,None]*Rt)+R.T@((wr*(l*(l+1)/(2*r*r)-1/r))[:,None]*R)
        S[sl,sl]=R.T@((wr*r*r)[:,None]*R)
        radial.append(R)
    for i,Ri in enumerate(radial):
        for j,Rj in enumerate(radial):
            Q[i*n:(i+1)*n,j*n:(j+1)*n]=qang[i,j]*Ri.T@((wr*r*r)[:,None]*Rj)
    return H,S,Q


def run(basis):
    H,S,Q=matrices(*basis)
    E,V=np.linalg.eigh(H)
    assert abs(E[0]+.5)<1e-11
    lever=[]
    for op,expected in ((S,129/4),(Q,15/2)):
        proj=V[:,1:].T@op@V[:,0]
        value=sum(proj**2/(E[1:]-E[0]))
        assert abs(value-expected)<2e-8
        lever.append(value)
    table=[]
    for B in CFG["field_values_au"]:
        energies=[]
        for eta in CFG["electric_quadrupole_relative"]:
            energy=np.linalg.eigvalsh(H+B**2/12*(S+(eta-1)*Q))[0]
            c4=-(43+10*(eta-1)**2)/192
            leading=-.5+B*B/4+c4*B**4
            energies.append({"eta":eta,"c4":c4,"energy":energy,"beyond_fourth":energy-leading})
        diff=energies[1]["energy"]-energies[0]["energy"]
        assert diff>0
        table.append({"field_au":B,"by_compensation":energies,"compensated_minus_bare":diff,
                      "quartic_difference":10*B**4/192,
                      "equal_quartic_distinct_finite_fields":energies[2]["energy"]-energies[0]["energy"]})
    return {"basis":basis,"inverse_moments_scalar_quadrupole":lever,"energies":table}


def close(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-6,abs_tol=2e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=[run(b) for b in CFG["basis"]]
    for a,b in zip(data[0]["energies"],data[1]["energies"]):
        for x,y in zip(a["by_compensation"],b["by_compensation"]):
            assert abs(x["energy"]-y["energy"])<1e-9
    report={"runs":data,"ten_tesla_leading_difference_hz":10/192*(10/CFG["atomic_B_tesla"])**4*CFG["hartree_hz"]}
    path=ROOT/"independent_results.json"
    if args.check:
        assert close(report,json.loads(path.read_bytes()))
        print("3527 hydrogen scalar/quadrupole separation and finite compensation checked")
    else:
        path.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
