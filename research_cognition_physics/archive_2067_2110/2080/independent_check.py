"""One-photon absorption/emission and a separately calibrated zero-momentum gap."""
import argparse
import hashlib
import json
from math import acos, cos, hypot, pi, sin, sqrt
from pathlib import Path

import numpy as np


def same(a, b):
    np.testing.assert_allclose(a, b, atol=3e-12, rtol=3e-12)


def projector(v):
    return np.outer(v, v.conj())


def four_stops():
    ident = np.eye(3)
    unit = np.diag(np.exp(2j*pi*np.arange(3)/3))
    theta = acos(2**(-.25))
    turn = np.array([[cos(theta), -sin(theta), 0], [sin(theta), cos(theta), 0], [0, 0, 1]])
    eye9 = np.eye(9)
    dark = np.kron(np.ones(2)/sqrt(2), eye9[6])  # |3,bar1>, symmetric over sites
    jump = np.zeros((3, 3))
    jump[2, 0] = jump[0, 2] = 1
    material = np.kron(np.diag([1, 0]), np.kron(jump, ident))
    for a, left in enumerate([ident, unit]):
        for b, right in enumerate([ident, turn@unit@turn.T]):
            u, v = left.reshape(-1)/sqrt(3), right.reshape(-1)/sqrt(3)
            h = np.block([[-projector(u), -.5*eye9], [-.5*eye9, -projector(v)]])
            vals, vectors = np.linalg.eigh(h)
            ground = vectors[:, abs(vals-vals[0]) < 1e-10]
            same(h@dark, -.5*dark)
            gap = -.5-vals[0]
            same(gap, sqrt((1+abs(np.vdot(u, v)))/2))
            weight = np.linalg.norm(ground.conj().T@material@dark)**2
            assert weight > .0001
            yield f"{a}{b}", float(gap), float(weight)


def rest_lines(d, mu_h, mu_l):
    return d + d*d/(2*(mu_h-d)), d - d*d/(2*(mu_l+d))


def kd(mu, x):
    return x*x/(hypot(mu, x)+mu)


def moving_lines(d, mu_h, mu_l, x, sign):
    bias = d - (mu_h-mu_l)
    high, low = hypot(mu_h, x), hypot(mu_l, x)
    diff = (mu_h-mu_l)*(mu_h+mu_l)
    a = (diff+2*bias*low-bias*bias)/(2*(low-bias-sign*x))
    e = (diff+2*bias*high+bias*bias)/(2*(high+bias-sign*x))
    same(a, d+kd(mu_h, x+sign*a)-kd(mu_l, x))
    same(e, d+kd(mu_h, x)-kd(mu_l, x-sign*e))
    return a, e


def clean(x):
    return round(float(x), 11) + 0.


def calculate():
    m = 20.
    output = {}
    gaps = []
    for name, gap, weight in four_stops():
        gaps.append(gap)
        a, e = rest_lines(gap, m, m-gap)
        rival_a, rival_e = rest_lines(gap, m, m)
        same(a, rival_a)
        pred = a*gap/(2*a-gap)
        same(e, pred)
        residual = (gap/2)*(1/rival_a+1/rival_e)-1
        same(residual, -gap*gap/(4*m*m-gap*gap))
        for mu_l in [m-gap, m, m+.7]:
            ra, re = rest_lines(gap, m, mu_l)
            same(ra-gap, kd(m, ra))
            same(gap-re, kd(mu_l, re))
            same(gap*(1/ra+1/re)/2-1, gap*(m-mu_l-gap)/((2*mu_l+gap)*(2*m-gap)))
            for x in [0., .4, 3.]:
                positive = moving_lines(gap, m, mu_l, x, 1)
                negative = moving_lines(gap, m, mu_l, x, -1)
                if abs(m-mu_l-gap) < 1e-10:
                    same(np.sqrt(np.array(positive)*negative), [ra, re])
        output[name] = {"zero_momentum_gap": clean(gap), "dark_to_ground_total_strength": clean(weight),
                        "shared_absorption": clean(a), "shell_linked_emission": clean(e),
                        "equal_inertia_emission": clean(rival_e), "equal_inertia_harmonic_residual": clean(residual)}
    a, e = rest_lines(1, m, m)
    plus, minus = [moving_lines(1., m, m, 3., sign) for sign in [1, -1]]
    gm = np.sqrt(np.array(plus)*minus)
    assert np.linalg.norm(gm-[a,e]) > 1e-4
    return {"energy_unit_g": 1, "example_dark_inertia_energy": m, "stops": output,
            "four_stop_dark_to_ground_gap_mixed_difference": clean(gaps[0]+gaps[3]-gaps[1]-gaps[2]),
            "equal_inertia_at_pc_3g_abs_em_geometric_means": [clean(x) for x in gm],
            "equal_inertia_at_rest_abs_em": [clean(a), clean(e)]}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    raw = (json.dumps(calculate(), indent=2)+"\n").encode("utf-8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        if path.read_bytes() != raw:
            raise SystemExit("recoil-line predictions differ")
    else:
        path.write_bytes(raw)
    print("2080 photon recoil and zero-momentum gap", hashlib.sha256(raw).hexdigest()[:12])
