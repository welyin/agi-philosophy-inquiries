"""Two helicities of a local tensor medium, with inertia from moving internal parts."""
from pathlib import Path
import argparse
import json
import math

import numpy as np


FOLDER = Path(__file__).resolve().parent
BASIS = list(np.diag(row) for row in np.eye(3))
for i, j in ((0, 1), (0, 2), (1, 2)):
    b = np.zeros((3, 3))
    b[i, j] = b[j, i] = 1 / math.sqrt(2)
    BASIS.append(b)
BASIS = np.array(BASIS)


def tt(h, n):
    p = np.eye(3) - np.outer(n, n)
    return p @ h @ p - p * (np.trace(p @ h) / 2)


def projector(q):
    n = q / np.linalg.norm(q)
    return np.einsum("aij,bij->ab", BASIS, np.array([tt(b, n) for b in BASIS]))


def polynomial(h, q):
    q2 = q @ q
    m = q2*np.eye(3) - np.outer(q, q)
    return m @ h @ m - m * (np.trace(m @ h) / 2)


def dynamical(q, par):
    inertia, inner, arm, stiff, gap = (par[key] for key in
        ("inertia", "internal_inertia", "arm", "stiffness", "internal_frequency"))
    spring = gap**2 * inner
    # The phase of each gradient follower was rotated by i to make the matrix real.
    g = arm * np.kron(q[:, None], np.eye(6))
    c = np.column_stack((-g / np.sqrt(inertia), np.eye(18) / np.sqrt(inner)))
    mat = spring * (c.T @ c)
    mat[:6, :6] += stiff * (q @ q)**2 * projector(q) / inertia
    return mat


def branches(q, par):
    i0, ib, arm, beta, gap = (par[key] for key in
        ("inertia", "internal_inertia", "arm", "stiffness", "internal_frequency"))
    t = beta*q**4/i0 + gap**2 * (1 + ib*arm**2*q**2/i0)
    d = beta*q**4*gap**2/i0
    upper = (t + math.sqrt(t*t - 4*d)) / 2
    lower = d / upper
    weight = (gap**2 - lower) / (upper - lower)
    dt = 4*beta*q**3/i0 + 2*gap**2*ib*arm**2*q/i0
    dd = 4*beta*q**3*gap**2/i0
    velocity = (dd - dt*lower) / ((upper-lower)*2*math.sqrt(lower))
    return math.sqrt(lower), math.sqrt(upper), weight, velocity


def results(cfg):
    a = cfg["lattice_spacing"]
    wave_numbers = cfg["axis_wave_numbers"]
    quadrupole = np.diag([1., -1., 0.])/math.sqrt(2)
    points = []
    for k in wave_numbers:
        q = 2*math.sin(k*a/2)/a
        w, high, z, vq = branches(q, cfg)
        vg = vq * math.cos(k*a/2)
        step = k*1e-5
        w_axis = lambda t: branches(2*math.sin(t*a/2)/a, cfg)[0]
        assert abs(vg - (w_axis(k+step)-w_axis(k-step))/(2*step)) < 1e-8
        points.append(dict(k=k, omega=w, upper_omega=high, bare_port_weight=z,
                           axis_group_speed=vg, emission_per_solid_angle=k*k*w*z/vg))
    angle_power = []
    for wave in ([0,0,8], [8,0,0], [5,5,0], [2,3,6]):
        q = 2*np.sin(np.array(wave)*a/2)/a
        n = q / np.linalg.norm(q)
        projected = tt(quadrupole, n)
        angle_power.append(float(np.sum(projected**2)))
        for b in BASIS:
            assert np.allclose(polynomial(b, q), np.linalg.norm(q)**4*tt(b,n))
        ev, U = np.linalg.eigh(dynamical(q, cfg))
        w, high, z, _ = branches(np.linalg.norm(q), cfg)
        assert np.max(np.abs(ev[:4])) < 2e-7
        assert np.allclose(ev[4:6], w*w)
        assert np.all(ev[6:] >= cfg["internal_frequency"]**2*(1-1e-12))
        assert np.isclose(ev[-1], high**2)
        # oscillator strengths for projection on the six original tensor coordinates
        assert np.allclose(U[:6,4:6] @ U[:6,4:6].T, z*projector(q), atol=1e-9)
    assert np.allclose(angle_power[:3], [1, .25, 0])
    lo, hi = points
    return {"axis_modes": points, "frequency_ratio": hi["omega"]/lo["omega"],
            "source_weight_ratio": hi["bare_port_weight"]/lo["bare_port_weight"],
            "emission_ratio": hi["emission_per_solid_angle"]/lo["emission_per_solid_angle"],
            "constant_residue_same_branches_emission_ratio":
                (hi["emission_per_solid_angle"]/hi["bare_port_weight"]) /
                (lo["emission_per_solid_angle"]/lo["bare_port_weight"]),
            "direction_factors": angle_power, "gauge_directions_removed": 4,
            "retained_low_modes": 2, "gapped_physical_modes": 18}


def tidy(x):
    if isinstance(x, dict):
        return {key: tidy(v) for key,v in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    return float(format(x, ".9g")) if isinstance(x,float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    answer = tidy(results(json.loads((FOLDER/"inputs.json").read_text(encoding="utf8"))))
    if args.check:
        assert answer == json.loads((FOLDER/"results.json").read_text(encoding="utf8"))
        print("3130 main OK")
    else:
        print(json.dumps(answer, indent=2))
