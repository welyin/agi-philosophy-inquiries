"""Finite operator-norm checks of shape rigidity for three label states."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def norm(a):
    return float(np.linalg.norm(a, ord=2))


def exp_i_h(t, h):
    eig, base = np.linalg.eigh(h)
    return (base*np.exp(1j*t*eig)) @ base.conj().T


def comm(a, b):
    return norm(a@b-b@a)


def certificate(e, eta):
    assert eta < .75
    d = (2*e/3)/(1-4*eta/3)
    raw_bound = 2*d
    if d < 1:
        raw_bound = min(raw_bound, d+math.expm1(d*d/(2*(1-d)**2)))
    return {"D_op":round(d,10),"distance_from_identity":round(raw_bound,10),
            "edge_map_condition_number_upper":round(math.sqrt((1+raw_bound)/(1-raw_bound)),10)
                if raw_bound<1 else None}


def run():
    n = 3
    eye = np.eye(n)
    z = np.diag(np.exp(2j*np.pi*np.arange(n)/n))
    x = np.roll(eye,1,axis=0)
    a = np.array([[.8, .25j, .15],[-.25j,-.5,.2],[.15,.2,-.3]])
    v = exp_i_h(.43,a)
    k = v@np.diag([1.2,1/.96,.8])@v.conj().T
    assert np.isclose(np.linalg.det(k),1)
    mean = np.trace(k).real/n
    d = norm(k-mean*eye)
    twirl = np.zeros_like(k)
    for i in (-1,0,1):
        for j in (-1,0,1):
            u = np.linalg.matrix_power(x,i) @ np.linalg.matrix_power(z,j)
            twirl += u@k@u.conj().T/9
    assert norm(twirl - mean*eye)<1e-13
    gt = norm(k-eye)
    # Choose path gates slightly miscalibrated in one common local frame.
    hx, hz = exp_i_h(.04,a)@x, exp_i_h(-.03,a)@z
    eta = norm(hx-x)+norm(hz-z)
    e = comm(k,hx)+comm(k,hz)
    cert = certificate(e,eta)
    assert d <= cert["D_op"] and gt <= cert["distance_from_identity"]

    # Strongly noncommuting holonomies with a spectator label.
    xx = np.array([[0,1,0],[1,0,0],[0,0,1]])
    zz = np.diag([1,-1,1])
    nonround = np.diag([2.,2.,.25])
    assert abs(comm(xx,zz)-2)<1e-12
    assert comm(xx,nonround)+comm(zz,nonround)==0
    # Exact irreducibility need not give a material-independent gap.
    h = x+x.T
    nearly_reducible = []
    fixed = np.diag([2.,1.,.5])
    for angle in (.1,.01,.001):
        t = exp_i_h(angle,h)
        offdiag = t[~np.eye(n,dtype=bool)]
        assert min(abs(offdiag))>0  # distinct eigenvalues of z, all mixing entries nonzero
        nearly_reducible.append({"angle":angle,"K_loop_residual":round(comm(t,fixed),9),
                                 "distance_K_from_identity":norm(fixed-eye)})

    path_lengths = [4,5]
    eps_per_edge, eta_per_edge = .002, .001
    return {"round":3079,"twirl_test":{"actual_D":round(d,9),"actual_distance_from_I":round(gt,9),
          "sum_residual":round(e,9),"sum_gate_error_upper":round(eta,9),
          "certificate":cert},
          "designed_error_budget":{"lengths":path_lengths,"per_edge_shape":eps_per_edge,
          "per_edge_gate":eta_per_edge,"certificate":certificate(sum(path_lengths)*eps_per_edge,
                                                                   sum(path_lengths)*eta_per_edge)},
          "reducible_noncommuting":{"loop_commutator_norm":2,
          "two_shape_residuals":[0,0],"eigenvalues_K":[2,2,.25]},
          "irreducible_with_closing_gap":nearly_reducible,
          "physical_comparator":{"DOI":"10.1038/s41534-021-00483-2",
          "label_dimension":2,"forward_reverse_holonomy_process_fidelities":[.98,.96],
          "measured_qutrit_shape_test":False}}


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--check",action="store_true")
    check=cmd.parse_args().check
    results=run()
    path=Path(__file__).with_name("independent_results.json")
    if check:
        if json.loads(path.read_text(encoding="utf-8"))!=results:
            raise SystemExit("Saved 3079 results differ")
        print("3079 three-label finite-error certificate verified")
    else:
        path.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
