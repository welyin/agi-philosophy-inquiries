"""Compute clamped energies from four-corner Hamiltonians; test the induced matrix force."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])


def unitary(h):
    e, v = np.linalg.eigh(h)
    return (v * np.exp(1j*e)) @ v.conj().T


def levels(u, v, t):
    n = len(u)
    h = np.zeros((4*n, 4*n), dtype=complex)
    for i, link in enumerate((u, v, u.conj().T, v.conj().T)):
        j = (i+1) % 4
        start = slice(i*n, (i+1)*n)
        end = slice(j*n, (j+1)*n)
        h[end, start] = -t*link
        h[start, end] = -t*link.conj().T
    return np.linalg.eigvalsh(h)


def main_face(u, v, t):
    spectrum = levels(u, v, t)
    n = len(u)
    # Forward transport around the loop as it acts on column colour vectors.
    holonomy = v.conj().T @ u.conj().T @ v @ u
    angles = np.angle(np.linalg.eigvals(holonomy))
    band = -2*t*np.cos(angles/4).sum()
    assert abs(band-spectrum[:n].sum()) < 1e-12
    return spectrum[:n].sum(), spectrum[n]-spectrum[n-1]


def finite_bridge(delta, y, a, t):
    bridge = unitary(a*y*X)
    total, min_gap = 0., math.inf
    for component in delta:
        energy, gap = main_face(unitary(a*component*Z/2), bridge, t)
        total += energy + 4*t
        min_gap = min(min_gap, gap)
    return total, min_gap


def curvature(fun, h):
    baseline = fun(0)

    def centered(step):
        return (fun(step) + fun(-step) - 2*baseline) / step**2

    return (4*centered(h/2)-centered(h))/3


def run_case(case, cfg):
    a, t, y = cfg["a"], cfg["hopping"], cfg["probe_y"]
    direction = np.array(case["direction"], dtype=float)
    delta = case["radius"] * direction / np.linalg.norm(direction)
    stiffness = curvature(lambda d: finite_bridge(delta, d, a, t)[0],
                          cfg["curvature_step"])
    s = np.sin(a*delta/2)
    chord = 4*np.dot(s,s)/a**2
    assert abs(stiffness-t*a**4*chord/4) < 1e-8
    z = s*math.sin(a*y)
    arcs = np.arcsin(z)
    exact_work = 8*t*np.sin(arcs/4)**2
    exact_force = -t*a*np.sin(arcs/2)*np.cos(a*delta/2)*math.sin(a*y)/np.sqrt(1-z*z)
    work, gap = finite_bridge(delta, y, a, t)
    assert abs(work-exact_work.sum()) < 3e-14
    for i in range(len(delta)):
        shift = np.zeros_like(delta)
        shift[i] = cfg["force_step"]
        fd = (finite_bridge(delta-shift,y,a,t)[0]-finite_bridge(delta+shift,y,a,t)[0])
        assert abs(fd/(2*shift[i])-exact_force[i]) < 3e-9
    return {"geometry": case["name"], "delta": delta.tolist(), "chord_squared": chord,
            "spectral_curvature": stiffness, "clamped_work_finite_y": work,
            "force_on_first_block": exact_force.tolist(), "finite_y_particle_hole_gap": gap}


def tangent_check(cfg):
    angles = np.array(cfg["root_test_angles"])
    y = np.array(cfg["root_test_real"])+1j*np.array(cfg["root_test_imag"])
    a, t = cfg["a"], cfg["hopping"]
    d = np.exp(1j*angles) - 1
    base = [unitary(angle*Z/2) for angle in angles]

    def exact(s):
        group = [unitary(s*a*np.array([[0,z],[z.conjugate(),0]])) @ u
                 for z,u in zip(y,base)]
        return sum(main_face(u,v,t)[0] for i,u in enumerate(group) for v in group[:i])

    hess = t*a*a/4 * (np.vdot(d,d).real*np.eye(len(d))-np.outer(d,d.conj()))
    h = curvature(exact, cfg["curvature_step"])
    assert abs(h-np.vdot(y,hess@y).real) < 1e-8
    assert np.linalg.norm(hess@d) < 1e-12
    return {"spectral_curvature": h, "root_hessian_eigenvalues": np.linalg.eigvalsh(hess).tolist()}


def nonabelian(cfg):
    t = cfg["hopping"]
    # A centre flux whose three eigenangles are all nonzero.
    w = np.exp(2j*np.pi/3)
    u = np.diag([1,w,w*w])
    v = np.roll(np.eye(3),1,axis=0)
    energy, gap = main_face(u,v,t)
    assert abs(energy+3*math.sqrt(3)*t) < 1e-11
    assert abs(gap-(math.sqrt(3)-1)*t) < 1e-11
    # Smooth SU(3) test, with colour mixing on two different pairs.
    h = np.diag([1.0,-0.2,-0.8])
    k = np.array([[0,0.7,0.3j],[0.7,0,0.6],[-0.3j,0.6,0]])
    comm = h@k-k@h
    norm2 = np.vdot(comm,comm).real
    ratios = []
    for scale in cfg["quartic_probe_scales"]:
        e, _ = main_face(unitary(scale*h),unitary(scale*k),t)
        ratios.append((e+6*t)/(t*scale**4*norm2/16))
    assert abs(ratios[-1]-1) < 0.005
    # Fill two fermions per colour on the SU(2) centre-flux example.
    half = levels(unitary(np.pi*Z/2),unitary(np.pi*X/2),t)[:4].sum()
    assert abs(half+4*math.sqrt(2)*t) < 1e-12
    return {"su3_centre_energy": energy, "su3_centre_gap": gap,
            "su3_smooth_coefficient_ratios": ratios, "su2_half_filled_pi_energy": half}


def same(a,b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a, list):
        return len(a)==len(b) and all(same(v,w) for v,w in zip(a,b))
    if isinstance(a, str):
        return a==b
    return math.isclose(a,b,rel_tol=1e-8,abs_tol=3e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    data = {"two_block_readouts":[run_case(c,cfg) for c in cfg["cases"]],
            "complex_tangent":tangent_check(cfg), "finite_colour":nonabelian(cfg)}
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert same(data,json.loads(path.read_bytes()))
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print("3334 occupied four-corner bands, compact bridge, force reversal and root Hessian verified")
