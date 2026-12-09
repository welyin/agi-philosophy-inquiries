"""Projected, complementary routing on the original half-filled chiral bands."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def axes_energy(angle, order):
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = (x + 1) / 2, w / 2
    radius = x[:, None, None]
    axes = [radius, radius*x[None, :, None], radius*x[None, None, :]]
    measure = 3*radius**2*w[:, None, None]*w[None, :, None]*w[None, None, :]
    k = [np.pi*u/2 for u in axes]
    nearest = [2*np.cos(angle)*np.sin(u) for u in k]
    third = [-2*np.sin(angle)*np.sin(3*u) for u in k]
    total = [a+b for a, b in zip(nearest, third)]
    norm = np.sqrt(sum(a*a for a in total))
    return [float(-np.sum(measure*sum(p*f for p, f in zip(part, total))/(3*norm)))
            for part in (nearest, third)]


def finite_shift(angle, length, baseline):
    k = 2*np.pi*(np.arange(length)+.5)/length
    one = 2*np.cos(angle)*np.sin(k)
    three = -2*np.sin(angle)*np.sin(3*k)
    f = one+three
    x, y, z = np.ix_(f, f, f)
    energy = np.sqrt(x*x+y*y+z*z)
    bonds = [-float(np.mean(part[None, None, :]*z/energy)) for part in (one, three)]
    q = 2*np.pi/length
    delta = -sum(e*(1-math.cos(l*q)) for e, l in zip(bonds, (1, 3)))/4
    return dict(length=length, shift=delta, kernel_over_q2=(baseline+delta)/q**2)


def ports(n):
    dark = (n-1)/math.sqrt(2*(1+n*n))
    bright = (1+n)/math.sqrt(2*(1+n*n))
    a, b = n*n*(1+dark**2), n*n*bright**2
    target = n*(1+n)**2/4
    remainder = n*(n-1)**4/(4*(1+n*n))
    assert abs(a+b-2*n*n)<3e-14 and abs((target-a)-remainder)<3e-15
    return dict(N=n, speed_A=a, speed_B=b, target=target, difference_from_target=remainder)


def calculate():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    base = json.loads((HERE/data["pump"]).read_text(encoding="utf8"))
    angle = json.loads((HERE/data["bands"]).read_text(encoding="utf8"))[-1]["root"]["angle"]
    integrals = []
    for order in data["orders"]:
        one, three = axes_energy(angle, order)
        shift = -(one+9*three)/8
        integrals.append(dict(order=order, first_bond=one, third_bond=three,
                              gradient_shift=shift, total=base["total_massless_gradient"]+shift))
    assert abs(integrals[-1]["gradient_shift"]-integrals[0]["gradient_shift"])<1e-11
    boxes = [finite_shift(angle, row["length"], row["total_kernel"])
             for row in base["finite_periodic_boxes"]]
    assert abs(boxes[-1]["kernel_over_q2"]-integrals[-1]["total"])<.001
    return dict(ports=[ports(n) for n in data["clock_ratios"]], integrals=integrals, boxes=boxes)


def close(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(close(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=2e-9, abs_tol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    results = calculate()
    out = HERE/"results.json"
    if parser.parse_args().check:
        assert close(results, json.loads(out.read_text(encoding="utf8")))
    else:
        out.write_text(json.dumps(results, indent=2)+"\n", encoding="utf8")
    print(json.dumps(results))
