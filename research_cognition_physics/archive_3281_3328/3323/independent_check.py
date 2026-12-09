"""Elastic photon polarization and finite-size response of the two earlier stationary balls."""
import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("stationary3322", HERE.parent / "3322/check.py")
stationary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stationary)
OMEGA = .5
MU = .25
Z = 200
ANGLES = (30, 60, 90, 120)


def triangle(q2, n=32):
    nodes, weights = np.polynomial.legendre.leggauss(n)
    x = (nodes[:, None] + 1)/2
    y = (1-x)*(nodes[None, :]+1)/2
    measure = np.outer(weights, weights)*(1-x)/4
    return float(3*np.sum(measure*(1-4*x*y)/(1+q2*x*y/MU**2)))


def polarizations(theta, mass, phi=.381):
    c, s = np.cos(theta), np.sin(theta)
    u = np.array([np.cos(phi), np.sin(phi), 0])
    v = np.array([-np.sin(phi), np.cos(phi), 0])
    z = np.array([0., 0., 1.])
    wp = OMEGA/(1+OMEGA*(1-c)/mass)
    p = OMEGA*np.r_[1., z]
    pp = wp*np.r_[1., c*z+s*u]
    metric = np.diag([1., -1., -1., -1.])
    V = (p@metric@pp)*metric - np.outer(metric@p, metric@pp)
    outgoing = np.array([np.r_[0., c*u-s*z], np.r_[0., v]])
    incoming = np.array([np.r_[0., u], np.r_[0., v]])
    q2 = 2*OMEGA*wp*(1-c)
    linear = 2*(outgoing@V@incoming.T)/q2
    circular = np.array([[1, 1j], [1, -1j]])/math.sqrt(2)
    helicity = circular.conjugate()@linear@circular.T
    assert np.max(np.abs(linear-np.diag([1., -1.]))) < 2e-13
    assert np.max(np.abs(helicity - np.array([[0.,1.],[1.,0.]]))) < 2e-13
    assert max(np.max(abs(pp@V)), np.max(abs(V@p))) < 2e-14
    return q2, math.sqrt(q2 + (q2/(2*mass))**2), wp


def elastic_sample(q, n, matter, update):
    box = 34
    initial = matter.solve(q, box, n)
    state, diagnostics = stationary.relax(matter, update, initial, q, Z, 1)
    r,u,s,_ = state
    a = 1 + stationary.scale_solution(r, u, s, Z, 1)/r
    # r^2 j(r). Its zero mode is fixed independently by the tail in the parent solution.
    weight = 2*u*u*(a-s/r) + s*s*a
    total = float(4*math.pi*r[0]*sum(weight))
    assert abs(total/diagnostics["tail_charge"]-1) < 2e-8
    norm = weight/np.sum(weight)
    def form(momentum):
        return float(norm @ np.sinc(momentum*r/math.pi))
    nodes = []
    previous_q, previous_f = 0., 1.
    for momentum in np.arange(.01, 1.41, .01):
        f = form(momentum)
        if f*previous_f < 0:
            lo,hi = previous_q,momentum
            for _ in range(40):
                mid = (lo+hi)/2
                if form(mid)*previous_f > 0:
                    lo = mid
                else:
                    hi = mid
            nodes.append((lo+hi)/2)
        previous_q,previous_f = momentum, f
    rows = []
    for angle in ANGLES:
        q2, spatial, wp = polarizations(math.radians(angle), diagnostics["E"])
        ff, loop = form(spatial), triangle(q2)
        assert abs(loop-triangle(q2, 48)) < 5e-12
        rows.append({"degrees": angle, "minus_t": q2, "spatial_q": spatial,
                     "Qball_form": ff, "Dirac_loop_form": loop,
                     "parallel_amplitude_over_soft_parallel_amplitude": ff*loop,
                     "lab_differential_rate_over_forward_limit": (wp/OMEGA*ff*loop)**2})
    return {"Q": q, "mesh": n, "mass": diagnostics["E"], "soft_source": total,
            "source_rms_radius": math.sqrt(float(norm @ (r*r))),
            "central_scale": diagnostics["central_a"], "spatial_form_first_zeros": nodes[:2],
            "angles": rows}


def run():
    cfg = json.loads((HERE.parent / "3322/inputs.json").read_bytes())
    matter = stationary.load_module("matter3308",cfg["original_matter"])
    update = stationary.load_module("update3320",cfg["fixed_charge_mass_update"])
    point = []
    for angle in ANGLES:
        q2, momentum, wp = polarizations(math.radians(angle), 1.)
        loop = triangle(q2)
        point.append({"degrees":angle, "minus_t":q2, "spatial_q":momentum,
                      "loop":loop, "rate_over_forward_limit":(wp/OMEGA*loop)**2})
    records = []
    for q in (2000,4000):
        coarse, fine = [elastic_sample(q, n, matter, update) for n in (425,850)]
        error = max(abs(x["Qball_form"]-y["Qball_form"])
                    for x,y in zip(coarse["angles"],fine["angles"]))
        assert error < .0004 and len(fine["spatial_form_first_zeros"]) >= 1
        fine["coarse_mesh_max_abs_form_change"] = error
        records.append(fine)
    assert records[1]["source_rms_radius"] > records[0]["source_rms_radius"]
    return {"omega": OMEGA, "Dirac_mass": MU, "Z": Z, "elementary_control": point,
            "elastic_balls": records, "linear_Jones_diagonal": [1,-1],
            "helicity_matrix": [[0,1],[1,0]], "finite_source_approximation":
            "static rest-frame source at spatial q; first background insertion, elastic Born, heavy ball"}


def equal(left, right):
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(v,right[k]) for k,v in left.items())
    if isinstance(left, list):
        return len(left)==len(right) and all(equal(a,b) for a,b in zip(left,right))
    if isinstance(left, float):
        return math.isclose(left,right,rel_tol=3e-7,abs_tol=2e-9)
    return left == right


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = run()
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        assert equal(result,json.loads(path.read_bytes()))
        print("3323 finite source and polarization checks passed")
    else:
        path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
