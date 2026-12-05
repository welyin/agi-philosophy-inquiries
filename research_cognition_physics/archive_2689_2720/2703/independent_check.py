"""Returnable Choi programs: interpolation witness, reciprocal filters, and Gram positivity."""
import argparse
import itertools
import json
from math import comb
from pathlib import Path
import numpy as np


def column(t, n):
    return np.array([np.sqrt(comb(n,k))*t**k for k in range(n+1)])/(1+t*t)**(n/2)


def forbidden_witness(n):
    nodes = np.linspace(-.32,.32,n+2)
    table = np.column_stack([column(t,n) for t in nodes])
    coeff = np.array([(1+t*t)**(n/2)/np.prod(t-np.delete(nodes,i))
                      for i,t in enumerate(nodes)])
    coeff /= np.linalg.norm(coeff)
    assert np.linalg.norm(table @ coeff) < 3e-14
    assert np.linalg.matrix_rank(table) == n+1 and min(abs(coeff)) > .01
    return n+2


def approved_filter(nodes,n):
    programs = np.column_stack([column(t,n) for t in nodes])
    gram = programs.T @ programs
    probability = float(np.linalg.eigvalsh(gram)[0])
    dual = np.linalg.pinv(programs)
    filters = [np.sqrt(probability)*np.outer(programs[:,i],dual[i])
               for i in range(len(nodes))]
    assert np.linalg.norm(dual @ programs-np.eye(len(nodes))) < 2e-13
    assert np.linalg.eigvalsh(sum(f.T @ f for f in filters))[-1] < 1+2e-12
    for i,j in itertools.product(range(len(nodes)),repeat=2):
        want = np.sqrt(probability)*programs[:,j] if i == j else 0
        assert np.linalg.norm(filters[i] @ programs[:,j]-want) < 2e-13
    return probability


def min_eigenvalue(p,gamma,r,phi):
    m = np.diag(np.exp(1j*np.array([phi,-phi])))
    d = (1-p)*np.eye(2)
    cross = r*(np.eye(2)-p*gamma*m)
    return np.linalg.eigvalsh(np.block([[d,cross],[cross.conj().T,d]]))[0]


def sdp_success(r,phi):
    p_lo, p_hi = 0., 1.
    for _ in range(46):
        p = (p_lo+p_hi)/2
        lo,hi = -1.,1.
        for _ in range(46):
            i = (2*lo+hi)/3
            j = (lo+2*hi)/3
            if min_eigenvalue(p,i,r,phi) < min_eigenvalue(p,j,r,phi):
                lo = i
            else:
                hi = j
        margin = max(min_eigenvalue(p,1,r,phi), min_eigenvalue(p,(lo+hi)/2,r,phi))
        if margin >= 0:
            p_lo = p
        else:
            p_hi = p
    return p_lo


def run():
    witnesses = [forbidden_witness(n) for n in [1,2,3,4]]
    a=approved_filter([-.31,0,.27],2)
    b=approved_filter([-.13,.21],1)
    checks=[]
    for r,phi in [(0.03,.28),(.33,.25),(.84,.32),(np.cos(.23),.115)]:
        direct = sdp_success(r,phi)
        if r <= np.tan(phi/2):
            expected = 1-r*np.sin(phi)
        else:
            v = 1-r*r*np.cos(phi)
            expected = (1-r*r)/(v+np.sqrt(v*v-(1-r*r)**2))
        assert abs(direct-expected) < 2e-10
        checks.append(round(float(direct),9))
    return {"round":2703,"minimal_forbidden_catalogues":witnesses,
            "two_source_reciprocal_filter_success":round(a*b,12),
            "two_source_catalogue_sizes":[3,2],"four_gram_optima":checks}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    target=Path(__file__).with_name("independent_results.json")
    report=run()
    if args.check:
        assert report == json.loads(target.read_text(encoding="utf-8"))
    else:
        target.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print("2703 independent checks passed")
