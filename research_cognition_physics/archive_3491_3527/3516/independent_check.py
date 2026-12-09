"""Drive the stress operator on an occupied or empty monopole zero mode."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from numpy.polynomial.legendre import Legendre, leggauss

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT/"independent_inputs.json").read_bytes())


def matrices(jmax,eta):
    x,w=leggauss(40)
    u,v=[],[]
    for j in range(jmax+1):
        p=Legendre.basis(j)
        u.append(math.sqrt((2*j+1)/2)*p(x))
        if j:
            v.append(math.sqrt((2*j+1)/(2*j*(j+1)))*np.sqrt(1-x*x)*p.deriv()(x))
    n=2*jmax+1
    f=np.zeros((n,n))
    weight=w*(3*x*x-1)/2
    f[:jmax+1,:jmax+1]=(np.array(u)*weight)@np.array(u).T
    f[jmax+1:,jmax+1:]=(np.array(v)*weight)@np.array(v).T
    h=np.zeros_like(f)
    for j in range(1,jmax+1):
        h[j,jmax+j]=h[jmax+j,j]=math.sqrt(j*(j+1))
    e,basis=np.linalg.eigh(h)
    deriv=basis.T@(-.5*(f@h+h@f)+8*eta*f)@basis
    return e,deriv


def drive(jmax,eta,steps_per_cycle):
    e,deriv=matrices(jmax,eta)
    initial=int(np.argmin(abs(e)))
    high=int(np.argmin(abs(e-math.sqrt(6))))
    low=int(np.argmin(abs(e+math.sqrt(6))))
    weights=abs(deriv[[high,low],initial])**2
    theory=np.array([(8*eta-sign*math.sqrt(6)/2)**2/10 for sign in (1,-1)])
    assert np.max(abs(weights-theory))<1e-13
    dt=2*math.pi/(math.sqrt(6)*steps_per_cycle)
    duration=dt*steps_per_cycle*CFG["cycles"]
    amp=CFG["drive_amplitude"]
    u=np.eye(len(e),dtype=complex)
    for i in range(steps_per_cycle*CFG["cycles"]):
        cur=np.diag(e)+amp*math.cos((i+.5)*dt*math.sqrt(6))*deriv
        vals,vec=np.linalg.eigh(cur)
        u=(vec*np.exp(-1j*vals*dt))@(vec.T@u)
    assert np.linalg.norm(u.T-u)<1e-10
    neg=e< -1e-9
    filled=neg.copy()
    filled[initial]=True
    diff_high=sum(abs(u[high,filled])**2)-sum(abs(u[high,neg])**2)
    diff_low=sum(abs(u[low,filled])**2)-sum(abs(u[low,neg])**2)
    observed=np.array([diff_high,diff_low])/(amp*duration/2)**2
    assert np.max(abs(observed-weights))<.001
    return {"steps_per_cycle":steps_per_cycle,"jmax":jmax,"frequency":math.sqrt(6),
            "duration":duration,"spectral_weights":weights.tolist(),
            "window_scaled_weights":observed.tolist(),
            "outgoing_electron_and_missing_hole_contrast":[diff_high,diff_low]}


def main():
    data=[]
    for eta in CFG["extra_eta"]:
        trials=[drive(j,eta,n) for j,n in zip(CFG["j_cutoffs"],CFG["steps_per_cycle"])]
        assert np.max(abs(np.array(trials[0]["window_scaled_weights"])-trials[1]["window_scaled_weights"]))<.001
        data.append({"eta":eta,"trials":trials})
    return data


def close(a,b):
    if isinstance(a,list):
        return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
    return math.isclose(a,b,abs_tol=3e-10,rel_tol=2e-8)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check=parser.parse_args().check
    r=main()
    path=ROOT/"independent_results.json"
    if check:
        assert close(r,json.loads(path.read_bytes()))
        print("3516 curvature-drive zero-mode occupancy, resolved charge and hole checked")
    else:
        path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf8")
