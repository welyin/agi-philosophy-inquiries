"""Stress of two interconverting fields, including the source-blind mass cut."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NORM = 1/(1920*math.pi**2)


def factors(s, a, b):
    if s <= (a+b)**2:
        return 0.
    return math.sqrt((1-(a+b)**2/s)*(1-(a-b)**2/s))


def integrate_cut(a, b, nodes, n):
    t, wt = np.polynomial.legendre.leggauss(n)
    u = (t+1)/2
    threshold = (a+b)**2
    # s=threshold/(1-u^2) removes the threshold root at the lower endpoint.
    # The large-s tail times the Jacobian is finite at the upper endpoint.
    s = threshold/(1-u*u)
    speed = u*np.sqrt(1-(a-b)**2/s)
    return (wt/2) @ (s**2*speed**5 / np.prod(s[:,None]+nodes,axis=1)
                      * (2*threshold*u)/(1-u*u)**2)


def matrices(weights):
    a, b = 1-weights, weights
    v = np.array([[a,b],[b,a],[math.sqrt(a*b),-math.sqrt(a*b)]])
    mult = np.array([1.,1.,2.])
    return [d*np.outer(x,x) for d,x in zip(mult,v)]


def study(cfg):
    m, M = cfg["light_mass"], cfg["heavy_mass"]
    pairs = [(m,m),(M,M),(m,M)]
    mats = matrices(cfg["heavy_pole_weight_in_A"])
    common = np.ones(2)/np.sqrt(2)
    blind = np.array(cfg["blind_probe"])/np.linalg.norm(cfg["blind_probe"])
    channels = {}
    # Independent angular integral of the Txy vertex 2 p_x p_y in the rest frame.
    mu, quadr = np.polynomial.legendre.leggauss(12)
    phi = np.arange(64)*2*np.pi/64
    ang = np.mean(np.cos(phi)**2*np.sin(phi)**2) * np.dot(quadr,(1-mu**2)**2)/2
    assert abs(ang - 1/15) < 1e-14
    for energy in cfg["energies"]:
        s = energy**2
        vels = [factors(s,*ab) for ab in pairs]
        cuts = [NORM*s**2*v**5*mat for v,mat in zip(vels,mats)]
        rho = sum(cuts)
        assert min(np.linalg.eigvalsh(rho)) > -1e-12
        for vec, name, zero in ((common,"common",2),(blind,"blind",0)):
            assert abs(vec@cuts[zero]@vec) < 1e-14
        intensities = [max(0.,float(v@rho@v)) for v in (common,blind)]
        channels[str(energy)] = {
            "pair_momenta_LL_HH_LH": [energy*v/2 for v in vels],
            "spectral_densities_common_and_blind": intensities,
            "per_equal_probe_norm_blind_over_common":intensities[1]/intensities[0],
        }
    nodes = np.array(cfg["euclidean_nodes"],dtype=float)
    logs = []
    for x in (nodes,nodes*2):
        moment = sum(NORM*integrate_cut(a,b,x,96)*mat for (a,b),mat in zip(pairs,mats))
        cross = sum(NORM*integrate_cut(a,b,x,48)*mat for (a,b),mat in zip(pairs,mats))
        assert np.allclose(moment,cross,rtol=1e-11,atol=1e-16)
        logs.append([float(v@moment@v) for v in (common,blind)])
    ratios = np.array(logs[1])/logs[0]
    minimum = np.array([4*m*m,(m+M)**2])
    floors = [np.prod((s+nodes)/(s+2*nodes)) for s in minimum]
    assert all(f < r < 1 for f,r in zip(floors,ratios))
    # Verify the divided-difference sign and the cancellation of arbitrary contacts.
    coeff = np.array([1/np.prod(x-np.delete(nodes,i)) for i,x in enumerate(nodes)])
    for power in range(3):
        assert abs(coeff@nodes**power)<1e-13
    spectral_mass = 5.
    assert np.isclose(-coeff@(1/(nodes+spectral_mass)),
                      1/np.prod(nodes+spectral_mass))
    return {"frequency_channels":channels,"positive_divided_differences":logs,
            "doubling_nodes_ratio_common_and_blind":ratios.tolist(),
            "support_only_lower_bounds":floors,
            "norm_real_scalar_Txy":NORM}


def tidy(x):
    if isinstance(x,dict):
        return {k:tidy(v) for k,v in x.items()}
    if isinstance(x,list):
        return [tidy(v) for v in x]
    return float(format(x,".9g")) if isinstance(x,float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = tidy(study(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    if args.check:
        assert json.loads((HERE/"results.json").read_text(encoding="utf8")) == data
        print("3134 main OK")
    else:
        print(json.dumps(data,indent=2))
