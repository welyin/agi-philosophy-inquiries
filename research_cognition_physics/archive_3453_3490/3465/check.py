"""Compare matched bands using their unstrained sea energy and independent carrier speeds."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def f(k, angle):
    return 2*(np.cos(angle)*np.sin(k)-np.sin(angle)*np.sin(3*k))


def mesh(order):
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = (x+1)/2, w/2
    r = x[:, None, None]
    k = [np.pi*t/2 for t in (r, r*x[None, :, None], r*x[None, None, :])]
    return k, 3*r**2*w[:, None, None]*w[None, :, None]*w[None, None, :]


def bands(k, angle):
    kinetic = np.sqrt(sum(f(t, angle)**2 for t in k))
    cost = sum(np.sin(t)**2 for t in k)/3
    return kinetic, cost


def moments(order, angle):
    k, weights = mesh(order)
    kinetic, cost = bands(k, angle)
    base = float(np.sum(weights*kinetic))
    weighted = float(np.sum(weights*kinetic*cost))
    return dict(order=order, sea_energy_amplitude=base, cost_energy_amplitude=weighted,
                eta=base/weighted, min_multiplier=2-base/weighted)


def velocity(k, n, angle, eta):
    p = (n-1)**2/(2*(1+n*n))
    group = lambda k: 2*(math.cos(angle)*math.cos(k)-3*math.sin(angle)*math.cos(3*k))
    scale = 1+p*(1-eta*math.sin(k)**2/3)
    derivative = -p*eta*math.sin(2*k)/3
    vel = n*n*(scale*group(k)+derivative*f(k, angle))
    return dict(k=k, bandspeed_ratio=vel/group(k), group_speed=vel)


def calc():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    angle = json.loads((HERE/cfg["bands"]).read_bytes())[-1]["root"]["angle"]
    seq = [moments(order, angle) for order in cfg["orders"]]
    eta = seq[-1]["eta"]
    assert abs(eta-seq[0]["eta"])<2e-11 and 1<eta<2
    finite = []
    for size in cfg["boxes"]:
        k = 2*np.pi*(np.arange(size)+.5)/size
        kinetic, cost = bands(np.ix_(k, k, k), angle)
        mismatch = np.mean(kinetic*(1-eta*cost))
        # Two occupied bands: uniform energy -2*y*(<E>+p*<E(w-1)>);
        # p''(1)=1/8 when differentiated with respect to y.
        finite.append(dict(length=size, unretuned_sea_mismatch=float(mismatch),
                           uniform_second_per_site=float(-mismatch/4)))
    assert abs(finite[-1]["unretuned_sea_mismatch"])<2e-7
    return dict(integrals=seq, heldout=[velocity(k, cfg["clock"], angle, eta)
                                         for k in cfg["carrier_momenta"]], boxes=finite)


def close(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(close(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=3e-9, abs_tol=1e-11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    result = calc()
    dest = HERE/"results.json"
    if parser.parse_args().check:
        assert close(result, json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(json.dumps(result))
