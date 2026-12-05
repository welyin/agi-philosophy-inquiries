"""Eliminate unknown emission intercepts using three parallel null planes (c=1)."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
MASS = 3.
IN_ENERGY = 5.


def event(cosine, nonconcurrent=False):
    pf = (IN_ENERGY**2 - MASS**2) / (2*IN_ENERGY)
    momentum = np.array([pf*math.sqrt(1-cosine*cosine), 0, pf*cosine])
    energy = np.array([pf, IN_ENERGY-pf])
    pxyz = np.vstack((momentum, -momentum))
    q = energy-pxyz[:, 2]
    assert abs(energy[1]**2 - pxyz[1] @ pxyz[1] - MASS**2) < 2e-13
    slope = pxyz[:, :2] / q[:, None]
    vertex_u = -.4
    vertex_b = np.array([1.7, -.3])
    intercept = vertex_b - vertex_u * slope
    if nonconcurrent:
        intercept[:, 1] += np.array([.63, -.63*q[0]/q[1]])
    return q, intercept, slope


def variance(q, intercept, slope, u):
    positions = intercept + u*slope
    center = np.average(positions, axis=0, weights=q)
    return float(q @ np.sum((positions-center)**2, axis=1))


def analyse(cosine, nonconcurrent):
    q, c, v = event(cosine, nonconcurrent)
    V = np.array([variance(q,c,v,u) for u in (1.,2.,3.,4.)])
    A = (V[2]-2*V[1]+V[0])/2
    B = (V[1]-V[0]-3*A)/2
    C = V[0]-A-2*B
    mass_q = MASS**2/(IN_ENERGY-A)
    min_variance = C-B*B/A
    assert abs(A*16+8*B+C-V[3]) < 1e-12
    assert abs(mass_q-q[1]) < 4e-14
    assert bool(min_variance > .1) == nonconcurrent
    two_plane = (math.sqrt(V[1])-math.sqrt(V[0]))**2
    if not nonconcurrent:
        assert abs(two_plane-A) < 1e-13 and abs(B/A-.4) < 5e-14
    else:
        assert abs(two_plane-A) > .03
    noise=.02
    interval=[MASS**2/(IN_ENERGY-A+noise),MASS**2/(IN_ENERGY-A-noise)]
    return {"projected_common_vertex":not nonconcurrent,
            "four_plane_variances":np.round(V,9).tolist(),
            "variance_curvature_coefficient":round(A,10),
            "two_plane_assumed_common_vertex_A":round(two_plane,10),
            "extrapolated_minimum_variance":round(max(0.,min_variance),10),
            "q_massive_three_plane":round(mass_q,10),
            "interval_if_variance_error_0p01":np.round(interval,10).tolist()}


def calculate():
    one,two = event(.5),event(-.5)
    q = np.concatenate((one[0],two[0]))/2
    intercept = np.vstack((one[1]+[.4,.3],two[1]-[.4,.3]))
    velocity = np.vstack((one[2],two[2]))
    pooled = [variance(q,intercept,velocity,u) for u in (1,2,3)]
    A = (pooled[2]-2*pooled[1]+pooled[0])/2
    q_harmonic = MASS**2/(IN_ENERGY-A)
    q_values = [one[0][1],two[0][1]]
    assert abs(q_harmonic-2/sum(1/x for x in q_values)) < 1e-13
    return {"round":2484, "example_units_c_1_E_total":IN_ENERGY, "mass":MASS,
            "plus":analyse(.5,False), "opposite_direction":analyse(-.5,False),
            "plus_misaligned":analyse(.5,True),
            "pooled_harmonic_momentum":round(q_harmonic,10),
            "pooled_arithmetic_momentum":round(np.mean(q_values),10)}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=json.dumps(calculate(),indent=2)+"\n"
    out=HERE/"independent_results.json"
    if args.check:
        assert out.read_text(encoding="utf-8")==payload
    else:
        out.write_text(payload,encoding="utf-8")
    print("2484 independent",hashlib.sha256(payload.encode()).hexdigest()[:12])
