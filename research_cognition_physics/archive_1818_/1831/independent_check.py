"""Equal-area two-sided fronts and conservative finite-clock inverse bounds."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


OUT = Path(__file__).with_name("independent_results.json")


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-12)


def number(x):
    return round(float(x), 10)


def front_sq(a, b, v):
    return np.maximum(np.einsum("...i,ij,...j->...", v,a,v),
                      np.einsum("...i,ij,...j->...", v,b,v))


def sharp_ratio(r):
    return 2*r*r/(1+r*r)


def local_bound(thickness):
    if thickness >= math.sqrt(2):
        return None
    return thickness/math.sqrt(2-thickness**2)


def net_certificate(count, low, high):
    # The samples cover unoriented directions in the comparison Q frame.
    delta = math.pi/(2*count)
    c, s = math.cos(delta), math.sin(delta)
    upper = high/c
    lower = low*c - math.sqrt(upper**2-low**2)*s
    thickness = upper/lower if lower > 0 else math.inf
    r = local_bound(thickness)
    return {"lines": count, "half_gap_degrees": number(math.degrees(delta)),
            "all_direction_support_lower": number(lower),
            "all_direction_support_upper": number(upper),
            "ellipse_linear_thickness_upper": number(thickness),
            "two_local_time_norms_factor_upper": None if r is None else number(r)}


def analytic_checks():
    angles = np.linspace(0, np.pi, 129)
    u = np.column_stack((np.cos(angles), np.sin(angles)))
    v = np.roll(u, 17, axis=0)*1.4
    # Congruence and common unit must not change the exact shape conclusions.
    change = np.array([[1.4,.37],[-.17,.93]])
    values = {}
    for r in (1., math.sqrt(2), 2., 5., 20.):
        a = np.diag([r,1/r])
        b = np.diag([1/r,r])
        f = lambda x: front_sq(a,b,x)
        c = sharp_ratio(r)
        close(f(u).max()/f(u).min(), c)
        j = (f(u+v)+f(u-v))/(2*(f(u)+f(v)))
        assert np.all(j <= c + 1e-11) and np.all(j >= 1/c - 1e-11)
        e1, e2 = np.eye(2)
        p,q = e1+e2,e1-e2
        close((f(p+q)+f(p-q))/(2*(f(p)+f(q))),c)
        close(local_bound(math.sqrt(c)), r)
        close(np.linalg.det(change@a@change.T), np.linalg.det(change@b@change.T))
        close(front_sq(change@a@change.T, change@b@change.T, u), f(u@change))
        values[str(number(r))] = {"max_parallelogram_ratio": number(c),
                                  "best_linear_thickness": number(math.sqrt(c))}
    return values


def echo(a, b, u, distance, toll):
    va = np.sqrt(np.einsum("...i,ij,...j->...", u,a,u))
    vb = np.sqrt(np.einsum("...i,ij,...j->...", u,b,u))
    return 2*np.minimum(distance/va, toll+distance/vb)


def calculate():
    exact = analytic_checks()
    q = np.array([1.,0.])
    angle = np.arange(64)*np.pi/64
    directions = np.column_stack((np.cos(angle), np.sin(angle)))
    identity = np.eye(2)
    hidden = {}
    for r in (2,10,100):
        b = np.diag([r*r,1/(r*r)])
        close(np.linalg.det(b), 1)
        close(echo(identity,b,directions,1,1), np.full(len(directions),2.))
        hidden[str(r)] = {"T_at_L1_all_headings": 2,
                          "T_along_fast_axis_at_L100": number(echo(identity,b,q,100,1))}
    # Common radar coordinates: each side has two unit tangents and equal area,
    # with opposite off-diagonal entries. Their diagonals reveal the mismatch.
    ga, gb = np.array([[1.,1/3],[1/3,1.]]), np.array([[1.,-1/3],[-1/3,1.]])
    a, b = np.linalg.inv(ga), np.linalg.inv(gb)
    close(np.linalg.det(ga),np.linalg.det(gb))
    close(np.max(front_sq(a,b,directions))/np.min(front_sq(a,b,directions)), 4/3)
    # Synthetic finite-window measurements: T lies in [199,201], not a fit.
    low, high = 200/201, 200/(199-1)
    return {"schema": 1, "equal_area_sharp": exact,
            "opposite_one_third_tangent_shears": {
                "each_tangent_squared_length": 1, "common_gram_determinant": "8/9",
                "two_direction_time_factor": "sqrt(2)", "parallelogram_factor": "4/3"},
            "finite_echo_illustration": {"wall_offset": 100, "true_T_interval_per_line": [199,201],
                                        "one_way_switch_toll_upper": .5,
                                        "sampled_support_interval": [number(low),number(high)],
                                        "net_certificates": [net_certificate(n,low,high)
                                                             for n in (4,8,16,32)]},
            "short_distance_hidden_anisotropy_examples": hidden}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        if result != json.loads(OUT.read_bytes()):
            raise SystemExit("Stored independent results differ.")
    else:
        OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("1831 independent PASS", sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
