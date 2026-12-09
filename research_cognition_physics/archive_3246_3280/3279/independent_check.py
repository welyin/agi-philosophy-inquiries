"""Joint memory of two gauge-invariant faces with identical one-face transfer laws."""
import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def calculate():
    cfg = json.loads((HERE/"independent_inputs.json").read_bytes())
    u = cfg["single_link_stiffness"]
    # Vertices number x+3y. Horizontal links run right, then verticals run up.
    edges = [(0,1),(1,2),(3,4),(4,5),(0,3),(1,4),(2,5)]
    incidence = np.zeros((6,7))
    for i,(a,b) in enumerate(edges):
        incidence[a,i],incidence[b,i] = -1,1
    left=np.array([1,0,-1,0,-1,1,0])
    right=np.array([0,1,0,-1,0,-1,1])
    assert not np.any(incidence @ np.column_stack([left,right]))
    cases=[]
    for g in cfg["cross_link_choices"]:
        metric = u*np.eye(7)
        metric[4,6] = metric[6,4] = g
        np.linalg.cholesky(metric)
        def cost(flux):
            return float(flux @ metric @ flux/2)
        for h in cfg["harmonics_checked"]:
            np.testing.assert_allclose([cost(h*left),cost(h*right)],2*u*h*h)
            np.testing.assert_allclose([cost(h*link) for link in np.eye(7)],u*h*h/2)
        same,opposite=[cost(left+sgn*right) for sgn in (1,-1)]
        np.testing.assert_allclose([same,opposite],[3*u-g,5*u+g])
        # Independent Brownian quadrature of charged-edge cross increment. The
        # remaining five independent phase increments are integrated analytically.
        nodes,weights=np.polynomial.hermite.hermgauss(20)
        x,y=np.meshgrid(nodes,nodes,indexing="ij")
        lag=cfg["euclidean_lag"]
        theta_a = np.sqrt(2*lag*u)*x
        theta_b = np.sqrt(2*lag*u)*(g/u*x+np.sqrt(1-(g/u)**2)*y)
        reduced=np.sum(weights[:,None]*weights[None,:]*np.cos(-theta_a+theta_b))/np.pi
        joint=np.exp(-2*u*lag)*reduced
        np.testing.assert_allclose(joint,np.exp(-lag*same),atol=2e-14)
        cases.append({"coupling":g, "single_face_energy":cost(left),"outer_loop_energy":same,
                      "opposed_loops_energy":opposite,"outer_loop_transfer":joint,
                      "outer_loop_Ramsey_cos":np.cos(cfg["real_time_window"]*same)})
    return cases


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check",action="store_true")
    values=calculate()
    target=HERE/"independent_results.json"
    if cli.parse_args().check:
        for row,ref in zip(values,json.loads(target.read_bytes()),strict=True):
            assert row.keys()==ref.keys()
            np.testing.assert_allclose(list(row.values()),list(ref.values()),atol=1e-12)
        print("3279 independent joint face transfer and phase holdout verified")
    else:
        target.write_text(json.dumps(values,indent=2)+"\n",encoding="utf8")
