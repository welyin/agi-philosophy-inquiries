"""Flat vortex boundary problem and first-order clock, rod and stress responses."""
import argparse
import json
from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

BASE = Path(__file__).resolve().parent


def solve(beta, radius, count):
    k = np.arange(count+1)
    nodes = radius*(1-np.cos(np.pi*k/count))/2
    weights = (-1.)**k
    weights[[0,-1]] *= .5
    delta = nodes[:, None] - nodes
    np.fill_diagonal(delta, 1.)
    der = (weights / weights[:, None]) / delta
    np.fill_diagonal(der, 0.)
    der -= np.diag(der.sum(axis=1))
    inner = slice(1,-1)
    r = nodes[inner]
    radial = der[inner]/r[:, None]
    df = (der@der)[inner] + radial
    dp = (der@der)[inner] - radial
    f = np.tanh(nodes*np.sqrt(beta))
    p = (1+np.sqrt(2)*nodes)*np.exp(-np.sqrt(2)*nodes)
    f[-1], p[-1] = 1., 0.

    def residual(f,p):
        u,v = f[inner],p[inner]
        return np.r_[df@f - (v/r)**2*u + beta*(1-u*u)*u,
                     dp@p - 2*u*u*v]

    for it in range(30):
        res = residual(f,p)
        norm = max(abs(res))
        if norm < 1e-9:
            break
        u,v = f[inner],p[inner]
        jac = np.block([[df[:,inner]+np.diag(-(v/r)**2+beta*(1-3*u*u)), np.diag(-2*u*v/r**2)],
                        [np.diag(-4*u*v), dp[:,inner]-np.diag(2*u*u)]])
        du,dv = np.split(np.linalg.solve(jac,-res),2)
        for cut in range(16):
            damp = .5**cut
            nf, np_ = f.copy(),p.copy()
            nf[inner] += damp*du
            np_[inner] += damp*dv
            if max(abs(residual(nf,np_))) < norm:
                f,p = nf,np_
                break
        else:
            raise ValueError("Newton line search failed")
    assert max(abs(residual(f,p))) < 1e-9
    fields = np.stack((f,p,der@f,der@p),axis=1)

    def stress(queries):
        queries = np.atleast_1d(queries)
        dif = queries[:, None]-nodes
        hits = dif == 0
        dif[hits] = 1.
        bary = weights/dif
        bary /= bary.sum(axis=1)[:,None]
        for j in np.flatnonzero(hits.any(axis=1)):
            bary[j] = hits[j]
        u,v,up,vp = (bary@fields).T
        a,b = up**2,(u*v/queries)**2
        mag,pot = .5*(vp/queries)**2,.5*beta*(1-u*u)**2
        return a+b+mag+pot,a-b+mag-pot,-a+b+mag-pot
    return stress


def observables(beta, endpoint, n, a, b):
    stress = solve(beta,endpoint,n)
    q,w = np.polynomial.legendre.leggauss(96)
    def integral(lo,hi,fun):
        r = (lo+hi)/2+(hi-lo)*q/2
        return float((hi-lo)/2 * (w@fun(r)))
    energy = lambda r: r*stress(r)[0]
    force = lambda r: np.asarray(r)*stress(r)[1]
    pressures = lambda r: r*(stress(r)[1]+stress(r)[2])
    mu = integral(0,endpoint,energy)
    mass_b = integral(0,b,energy)
    slope_b = b*force(np.array([b]))[0]+2*mass_b
    output = dict(mu_over_2pi=mu, virial=integral(0,endpoint,pressures),
                  inner_release_accel=-float(force([a])[0]), clock_shift=integral(a,b,force),
                  radar_duration_shift=-2*integral(a,b,lambda r:(b-r)*force(r)),
                  circle_slope_loss_at_b=slope_b)
    assert abs(integral(0,b,pressures)-b*b*stress([b])[1][0]) < 2e-7
    return output


def run(config):
    a,b = config["static_radii"]
    rows = []
    for beta in config["beta"]:
        coarse = observables(beta,16.,72,a,b)
        fine = observables(beta,20.,96,a,b)
        assert max(abs(fine[k]-coarse[k]) for k in fine) < 2e-6
        assert abs(fine["virial"]) < 2e-7
        if beta == 1:
            assert abs(fine["mu_over_2pi"]-1) < 3e-8 and abs(fine["clock_shift"]) < 3e-8
        else:
            assert abs(fine["clock_shift"]) > 1e-3
        rows.append(dict(beta=beta,**{k:round(v,8) for k,v in fine.items()}))
    assert rows[0]["inner_release_accel"]*rows[-1]["inner_release_accel"] < 0
    return dict(units="e=v=1; acceleration, clock shift, echo shift and 1-C' divided by 4 pi G", rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    opts = ap.parse_args()
    data = run(json.loads((BASE/"inputs.json").read_text(encoding="utf8")))
    out = BASE/"results.json"
    if opts.check:
        saved = json.loads(out.read_text(encoding="utf8"))
        assert data["units"] == saved["units"]
        for u,v in zip(data["rows"],saved["rows"],strict=True):
            assert set(u)==set(v) and all(abs(u[k]-v[k]) < 2e-7 for k in u)
    else:
        out.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    print(json.dumps(data))
