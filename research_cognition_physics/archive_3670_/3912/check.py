"""Whole-arm interference allowed by a common environment on 13 narrow cells."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def conditional_overlap(angles):
    # Purification of an equal mixture of two opposite phase labels.
    kets = np.array([[np.exp(-1j*t), np.exp(1j*t)] for t in angles])/math.sqrt(2)
    gram = kets.conj() @ kets.T
    assert np.linalg.eigvalsh(gram).min() > -1e-12
    return gram


def phase_bound(v, n):
    theta = n*math.acos(v)
    if theta >= math.pi/2:
        raise ValueError("phase bound requires a positive long-link quadrature")
    return math.asin(max(0., 1-math.cos(theta)/v**n))


def calculate(d):
    n, remainder = divmod(d["recoil_units_wide"], d["recoil_units_link"])
    assert remainder == 0
    nodes = np.arange(n+1)
    middle = d["settings"]["intermediate_node"]
    eps = d["settings"]["example_absolute_quadrature_uncertainty"]
    sign_limit = math.cos(math.pi/(2*n))
    examples = []
    for v in d["settings"]["equal_visibility_examples"]:
        alpha = math.acos(v)
        forward = conditional_overlap(alpha*nodes)
        alternating = conditional_overlap(alpha*(nodes%2))
        assert np.allclose(np.diag(forward,1),v)
        assert np.allclose(np.diag(alternating,1),v)
        edge_product = v**n
        sharp_real = math.cos(n*alpha)
        assert math.isclose(forward[0,-1].real, sharp_real, abs_tol=1e-14)
        midpoint = [float(g[0,middle].real) for g in (forward,alternating)]
        broad = [float(g[0,-1].real) for g in (forward,alternating)]
        # Check every three-state disk on both Gram matrices.
        for g in (forward,alternating):
            for i in range(n-1):
                for j in range(i+1,n):
                    for k in range(j+1,n+1):
                        rad = math.sqrt(max(0,1-abs(g[i,j])**2)*
                                        max(0,1-abs(g[j,k])**2))
                        assert abs(g[i,k]-g[i,j]*g[j,k]) <= rad+3e-14
        examples.append({"v":v, "edge_product":edge_product,
            "real_lower_bound":sharp_real,"two_models_wide":broad,
            "source_on_over_off_wide":broad[0]/broad[1],
            "two_models_intermediate":midpoint,
            "intermediate_separation_after_two_error_allowances":
                abs(midpoint[0]-midpoint[1])-2*eps,
            "disk_phase_upper_bound_radians":phase_bound(v,n) if v>sign_limit else None})
    lo = math.nextafter(sign_limit, 1.)
    hi = 1.
    for _ in range(60):
        mid = (lo+hi)/2
        if phase_bound(mid,n) > d["settings"]["requested_phase_bound_rad"]:
            lo=mid
        else:
            hi=mid
    # The exchange coherence of two jointly controlled interferometers
    # need not be a Gram correlation over a single path label.
    pair_phase = np.triu(np.full((3, 3), np.pi), k=1)
    differential = np.exp(1j * (pair_phase - pair_phase.T))
    eig = np.linalg.eigvalsh(differential)
    assert np.allclose(eig, [-1., 2., 2.])
    return {"unrestricted_differential_example_eigenvalues":eig.tolist(), "cells":n,"visibility_for_strict_positive_real_must_exceed":sign_limit,
            "equal_visibility_sufficient_for_target_phase":hi, "examples":examples}


def compare(actual, expected):
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for k in expected: compare(actual[k],expected[k])
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected): compare(a,b)
    elif expected is None: assert actual is None
    else: assert math.isclose(actual,expected,rel_tol=1e-11,abs_tol=1e-14)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    results=calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8")))
    if args.check:
        compare(results,json.loads((HERE/"results.json").read_text(encoding="utf8")))
        print("3912 conditional Gram, two source settings and finite coherence bounds OK")
    else:
        print(json.dumps(results,ensure_ascii=False,indent=2))
