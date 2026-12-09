"""Complete-energy scaling at fixed entropy with noncommuting exchange bonds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def operators(cfg, n, law):
    size = len(n)
    ports = [np.zeros((size,size)) for _ in n]
    for i, gap in enumerate(cfg["gaps"]):
        ports[i][i,i] = gap
    for i,j,strength in cfg["links"]:
        if law == "linear":
            dl, dr = .5, .5
        else:
            dl, dr = .5*math.sqrt(n[j]/n[i]), .5*math.sqrt(n[i]/n[j])
        ports[i][i,j] = ports[i][j,i] = strength*dl
        ports[j][i,j] = ports[j][j,i] = strength*dr
    # Euler's identity also holds for the homogeneous geometric-mean model.
    return sum(x*h for x,h in zip(n,ports)),ports


def state(energies,beta):
    w = np.exp(-beta*(energies-energies.min()))
    p = w/w.sum()
    return p,float(-p@np.log(p))


def equilibrium(cfg, n, entropy, law):
    ham, ports = operators(cfg,n,law)
    e,v = np.linalg.eigh(ham)
    lo,hi=0.,4*cfg["beta"]
    assert state(e,hi)[1] < entropy
    for _ in range(65):
        mid = (lo+hi)/2
        if state(e,mid)[1] > entropy:
            lo=mid
        else:
            hi=mid
    beta=(lo+hi)/2
    p,_=state(e,beta)
    return beta,float(p@e),np.array([p@np.diag(v.T@h@v) for h in ports])


def run(cfg):
    n=np.ones(len(cfg["gaps"]))
    h,ports=operators(cfg,n,"linear")
    e,v=np.linalg.eigh(h)
    beta=cfg["beta"]
    p,s=state(e,beta)
    assert np.max(np.abs(ports[0]@ports[1]-ports[1]@ports[0])) > .01
    centered=[]
    for port in ports:
        m=v.T@port@v
        centered.append(m-np.eye(len(n))*(p@np.diag(m)))
    weights=np.diag(p)
    for i in range(len(n)):
        for j in range(i):
            weights[i,j]=weights[j,i]=(p[i]-p[j])/(math.log(p[i])-math.log(p[j]))
    gram=np.array([[np.sum(weights*a*b) for b in centered] for a in centered])
    col=gram@n
    hess=-beta*(gram-np.outer(col,col)/(n@col))
    assert np.max(np.abs(hess@n)) < 1e-12
    assert np.max(np.linalg.eigvalsh(hess)) < 1e-12
    contact=np.zeros_like(hess)
    rho=(v*p)@v.T
    for i,j,strength in cfg["links"]:
        contrast=np.zeros_like(n)
        contrast[i],contrast[j]=1,-1
        contact -= .25*strength*2*rho[i,j]*np.outer(contrast,contrast)
    direction=np.array(cfg["direction"])
    delta=cfg["delta"]
    out={}
    for law,matrix in (("linear",hess),("geometric",hess+contact)):
        bp,up,mp=equilibrium(cfg,n+delta*direction,s,law)
        bm,um,mm=equilibrium(cfg,n-delta*direction,s,law)
        slope=(mp-mm)/(2*delta)
        assert np.max(np.abs(slope-matrix@direction)) < 2e-8
        assert abs((up+um-2*(p@e))/delta**2-direction@matrix@direction) < 2e-7
        other_beta, other_e, _ = equilibrium(cfg,1.35*n,s,law)
        assert math.isclose(other_beta,beta/1.35,rel_tol=1e-12)
        assert math.isclose(other_e,1.35*float(p@e),rel_tol=1e-12)
        out[law]={"energy_curvature":float(direction@matrix@direction),
                  "three_source_slopes":[float(x) for x in matrix@direction],
                  "held_out_meter_slope":float(slope[cfg["meter_site"]]),
                  "common_gain_beta":other_beta}
    return {"spectrum":e.tolist(), "entropy_nats":s, "linear_hessian_eigenvalues":
            [float(x) if abs(x)>1e-13 else 0. for x in np.linalg.eigvalsh(hess)],
            "port_laws":out, "contact_curvature_difference":float(direction@contact@direction)}

def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
