"""Static stiffness from occupied eigenvector gradients; an independently normalized exterior clock."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def moments(angle, eta, order):
    x, w = np.polynomial.legendre.leggauss(order)
    x, w = (x+1)/2, w/2
    r = x[:, None, None]
    k = [np.pi*t/2 for t in (r, r*x[None, :, None], r*x[None, None, :])]
    measure = 3*r**2*w[:, None, None]*w[None, :, None]*w[None, None, :]
    f = [2*(np.cos(angle)*np.sin(t)-np.sin(angle)*np.sin(3*t)) for t in k]
    df = [2*(np.cos(angle)*np.cos(t)-3*np.sin(angle)*np.cos(3*t)) for t in k]
    energy = np.sqrt(sum(u*u for u in f))
    cost = sum(np.sin(t)**2 for t in k)/3
    weight = 2-eta*cost
    density = sum(v*v*(1-(u/energy)**2) for u, v in zip(f, df))/(3*energy)
    return float(np.sum(measure*density)), float(np.sum(measure*weight*density))


def stiffness(n, pump, i0, iw):
    norm = np.sqrt(2*(1+n*n))
    bright = (1+n)/norm
    dark = (n-1)/norm
    db = (1-n)/((1+n*n)*norm)
    dd = (1+n)/((1+n*n)*norm)
    return 2*pump+2*(i0*(bright+n*db)**2+iw*(dark+n*dd)**2)


def static_clock(source_ratio, pump, i0, iw):
    x, w = np.polynomial.legendre.leggauss(32)
    base = stiffness(1., pump, i0, iw)
    def optical_length(n):
        points = n+(1-n)*(x+1)/2
        return (1-n)*float(w@np.sqrt(stiffness(points, pump, i0, iw)/base))/2
    lo, hi = .4, 1.
    assert optical_length(lo)>source_ratio
    for _ in range(50):
        mid = (hi+lo)/2
        if optical_length(mid)>source_ratio:
            lo = mid
        else:
            hi = mid
    return (hi+lo)/2


def calc():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    eta = json.loads((HERE/cfg["matched_band"]).read_bytes())["integrals"][-1]["eta"]
    angle = json.loads((HERE/cfg["original_bands"]).read_bytes())[-1]["root"]["angle"]
    pump = json.loads((HERE/cfg["original_pump"]).read_bytes())["pump_hopping_times_n0"]
    data = []
    for order in cfg["orders"]:
        i0, iw = moments(angle, eta, order)
        z = stiffness(1., pump, i0, iw)
        dz = iw-i0
        beta = .5-dz/(4*z)
        h = .0001
        dz_fd = (stiffness(1.+h, pump, i0, iw)-stiffness(1.-h, pump, i0, iw))/(2*h)
        assert abs(dz-dz_fd)<1e-7 and beta<.625
        data.append(dict(order=order, I0=i0, Iw=iw, Z=z, dZ=dz, dZ_difference=dz_fd,
                         beta=beta, second_bend_over_pi=6-2*beta-.25,
                         upper_bound_at_fixed_pump=.5+i0/(4*(2*pump+2*i0))))
    assert abs(data[-1]["Iw"]-data[0]["Iw"])<1e-10
    clocks = []
    for s in cfg["source_over_radius"]:
        n = static_clock(s, pump, i0, iw)
        clocks.append(dict(A_over_r=s, lapse=n, beta_from_finite_radius=.5+(n-1+s)/s**2))
    return dict(integrals=data, clocks=clocks)


def close(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(close(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=2e-8, abs_tol=1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = calc()
    dest = HERE/"results.json"
    if parser.parse_args().check:
        assert close(data, json.loads(dest.read_bytes()))
    else:
        dest.write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
    print(json.dumps(data))
