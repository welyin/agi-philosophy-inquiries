"""A real right-corner readout versus a cyclic average on identical triangles."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def operators(n, flux, cyclic, open_frame=False, gauge=None):
    domain = range(n+1) if open_frame else range(1, n)
    sites = [(x, y) for x in domain for y in domain]
    size = len(sites)
    lookup = dict(zip(sites, range(size)))
    gauge = gauge or {}
    def transport(i, j):
        x, y = i[0]-n/2, i[1]-n/2
        xx, yy = j[0]-n/2, j[1]-n/2
        return np.exp(1j*(flux*(x*yy-y*xx) + gauge.get(i, 0)-gauge.get(j, 0)))
    eye = np.eye(size, dtype=complex)
    empty = np.zeros(size, dtype=complex)
    def row(p):
        return eye[lookup[p]] if p in lookup else empty
    area = np.zeros((size, size), dtype=complex)
    lap = np.zeros_like(area)
    diag = np.zeros_like(area)
    adj = np.zeros_like(area)
    for x in range(n):
        for y in range(n):
            a, b, c, d = (x,y), (x+1,y), (x,y+1), (x+1,y+1)
            for vertices in ((b,d,a), (c,a,d)):
                for corner in (range(3) if cyclic else (0,)):
                    p,q,r = vertices[corner:]+vertices[:corner]
                    u = transport(p,q)*row(q)-row(p)
                    v = transport(p,r)*row(r)-row(p)
                    cross = np.outer(u.conj(), v)
                    area += (cross-cross.conj().T)/(4j*(3 if cyclic else 1))
    for p in sites:
        for dx, dy in ((1,0), (0,1), (1,1)):
            q = (p[0]+dx,p[1]+dy)
            if q in lookup:
                i, j = lookup[p], lookup[q]
                adj[i,j] = transport(p,q)
                adj[j,i] = adj[i,j].conjugate()
                if dx and dy:
                    diag[i,j], diag[j,i] = adj[i,j], adj[j,i]
    if not open_frame:
        lap = 6*eye-adj
        expected = -math.sin(flux)*(adj/6 if cyclic else diag/2)
        np.testing.assert_allclose(area, expected, atol=4e-15)
    return lap, area, sites


def packet(sites, end):
    v = np.zeros(len(sites), dtype=complex)
    for p in [(2,2), end]:
        v[sites.index(p)] = 1/math.sqrt(2)
    return v


def run():
    n, lam, flux, dwell = 4, .42, .41, 1.7
    _, azero, _ = operators(n, 0., False, open_frame=True)
    _, bzero, _ = operators(n, 0., True, open_frame=True)
    np.testing.assert_allclose(azero, bzero, atol=3e-15)
    results = {}
    for cyclic, tag in ((True, "cyclic"), (False, "right_corner")):
        k, ap, sites = operators(n, flux, cyclic)
        km, am, _ = operators(n, -flux, cyclic)
        angles = {(i,j): .29*i*i-.13*i*j+.23*j for i in range(n+1) for j in range(n+1)}
        change = np.diag([np.exp(1j*angles[p]) for p in sites])
        kg, ag, _ = operators(n, flux, cyclic, gauge=angles)
        np.testing.assert_allclose(kg+lam*ag, change@(k+lam*ap)@change.conj().T, atol=3e-15)
        hp, hm = k+lam*ap, km+lam*am
        ep, up = np.linalg.eigh(hp)
        em, um = np.linalg.eigh(hm)
        rows = {}
        for direction, end in (("x",(3,2)), ("y",(2,3)), ("diagonal",(3,3))):
            v = packet(sites, end)
            odd_work = np.vdot(v,(hp-hm)@v).real
            predicted = -lam*math.sin(flux)*(1/3 if cyclic else int(direction=="diagonal"))
            np.testing.assert_allclose(odd_work, predicted, atol=2e-15)
            vp = up@(np.exp(-1j*dwell*ep)*(up.conj().T@v))
            vm = um@(np.exp(-1j*dwell*em)*(um.conj().T@v))
            overlap = np.vdot(vm, vp)
            rows[direction] = {"E_plus_minus_E_minus": odd_work,
                               "support_coherence_real": overlap.real,
                               "support_coherence_imag": overlap.imag}
        results[tag] = {"lowest_positive_field": ep[0], "lowest_negative_field": em[0],
                        "odd_ground_energy": ep[0]-em[0], "ports": rows}
    assert not math.isclose(results["cyclic"]["odd_ground_energy"],
                            results["right_corner"]["odd_ground_energy"], abs_tol=1e-5)
    return {"triangle_flux": flux, "lambda": lam, "dwell": dwell, "square_side": n,
            "configurations": results}


def check(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:
            check(x[k],y[k])
    else:
        np.testing.assert_allclose(x,y,rtol=2e-10,atol=2e-12)


if __name__=="__main__":
    r = run()
    path = HERE/"independent_results.json"
    if "--check" in sys.argv:
        check(r,json.loads(path.read_text(encoding="utf-8")))
        print("3634 independent: OK")
    else:
        path.write_text(json.dumps(r,indent=2)+"\n",encoding="utf-8")
