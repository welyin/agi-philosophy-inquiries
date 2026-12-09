"""Explicit final-state spinors, recoil phase space and finite-baseline clocks."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss


HERE = Path(__file__).resolve().parent
ONE = np.eye(2)
ZERO = np.zeros((2, 2))
PAULI = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
G0 = np.diag([1, 1, -1, -1])
GAMMA = np.array([G0, *(np.block([[ZERO, s], [-s, ZERO]]) for s in PAULI)])


def slash(p):
    return p[..., 0, None, None] * G0 - np.einsum("...i,ijk->...jk", p[..., 1:], GAMMA[1:])


def spin_pair(beta, z):
    # m=1, e=y=1. The two spin states of each outgoing particle are the
    # columns of the u and v matrices. No incoming spin average for phi.
    energy = 1 / math.sqrt(1 - beta**2)
    k = energy * np.array([1., 0., 0., 1.])
    three = energy * beta * np.column_stack((np.sqrt(1 - z*z), np.zeros_like(z), z))
    p = np.column_stack((np.full_like(z, energy), three))
    anti = np.column_stack((np.full_like(z, energy), -three))
    spin_p = np.einsum("zi,ijk->zjk", three, PAULI) / (energy + 1)
    ids = np.broadcast_to(ONE, spin_p.shape)
    u = math.sqrt(energy + 1) * np.concatenate((ids, spin_p), axis=1)
    v = math.sqrt(energy + 1) * np.concatenate((-spin_p, ids), axis=1)
    ubar = u.conj().transpose(0, 2, 1) @ G0
    d1 = -2 * energy * (energy - three[:, 2])
    d2 = -2 * energy * (energy + three[:, 2])
    left_prop = (slash(p-k) + np.eye(4)) / d1[:, None, None]
    right_prop = (slash(k-anti) + np.eye(4)) / d2[:, None, None]
    def amplitude(eps):
        vertex = slash(eps)
        fermion = ubar @ (vertex @ left_prop + right_prop @ vertex) @ v
        scalar = 2 * (((2*p-k) * (eps * [1,-1,-1,-1])).sum(axis=1) / d1
                      - ((2*anti-k) * (eps * [1,-1,-1,-1])).sum(axis=1) / d2)
        return fermion, scalar
    ward_f, ward_s = amplitude(k / energy)
    assert max(np.max(abs(ward_f)), np.max(abs(ward_s))) < 1e-9
    traces = []
    for eps in np.eye(4)[1:3]:
        fermion, scalar = amplitude(eps)
        traces.append([np.sum(abs(fermion)**2, axis=(1, 2)), abs(scalar)**2])
    return np.mean(traces, axis=0)


def forward_response(order, fractions):
    z, wz = leggauss(order)
    # The two hemisphere integrations use z=±(1-u²) to sample the collinear end.
    u, wu = (z+1)/2, wz/2
    cosines = np.concatenate((1-u*u, u*u-1))
    weights = np.tile(2*u*wu, 2)
    # A direct beta integral is adequate after endpoint angular clustering.
    result = np.zeros((len(fractions), 2))
    for speed, weight in zip(u, wu):
        norms = spin_pair(speed, cosines) @ weights
        measure = weight * speed**2 * (1-speed**2) / 8
        result += norms * (measure / (1-fractions**2*(1-speed**2)**2))[:, None]
    return result


def run():
    fractions = np.array([0., .5, .85])
    coarse = forward_response(92, fractions)
    moments = forward_response(160, fractions)
    np.testing.assert_allclose(moments, coarse, atol=1.4e-8, rtol=0)
    np.testing.assert_allclose(moments[0], [11/45, 2/45], atol=2e-9, rtol=0)
    rows = []
    for fraction, (d, s) in zip(fractions, moments):
        values = np.array([d, s]) / moments[0]
        assert np.all(values >= 1) and max(values) <= 1/(1-fraction**2)
        rows.append({"s_over_pair_threshold": fraction, "dirac_moment": d, "scalar_moment": s,
                     "dirac_shape": values[0], "scalar_shape": values[1], "four_scalar_over_dirac": 4*s/d})
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    summary = json.loads((HERE/cfg["source_data"]).read_text(encoding="utf-8"))
    m, zkin, vac = cfg["charged_mass"], cfg["Z"], cfg["vacuum"]
    pref = cfg["charge_alpha"] / (4 * math.pi * m*m*zkin*vac*vac)
    bodies = [x for x in summary["mesh_results"][-1]["samples"] if x["Z"] == zkin]
    nodes, weights = leggauss(64)
    data = []
    for body in bodies:
        for b in (256, 512):
            # End clocks at fixed inertial z=-b,+b, both linear polarisations.
            # Integrate (partial_z phi)^2 directly along this finite path.
            coord = b * nodes
            D = body["D"]
            grad = math.sqrt(zkin) * D * coord/(b*b + coord*coord)**1.5
            light_time = pref*moments[0,0]*b*(weights @ (grad**2))
            asymptotic = pref*moments[0,0]*zkin*D*D*math.pi/(8*b**3)
            assert abs(light_time / asymptotic - .5) < 1e-14
            data.append({"Q":body["bar_Q"], "b":b, "dirac_clock_delay_to_order_D2":light_time,
                         "infinite_path_delay":asymptotic, "four_scalar_clock_delay":light_time*4*moments[0,1]/moments[0,0]})
    return {"pair_cuts":rows, "finite_baseline_clocks":data}


def compare(a,b):
    if isinstance(b,dict):
        return a.keys()==b.keys() and all(compare(a[k],v) for k,v in b.items())
    if isinstance(b,list):
        return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-10,abs_tol=1e-25)


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--check", action="store_true")
    args = options.parse_args()
    result = run()
    path = HERE/"independent_results.json"
    if args.check:
        assert compare(json.loads(path.read_text(encoding="utf-8")), result)
        print("3325 explicit pair amplitudes and finite clock baselines checked")
    else:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
