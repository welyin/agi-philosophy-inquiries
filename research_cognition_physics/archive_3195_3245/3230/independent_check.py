"""Free-scalar lattice check from the two-point function of the primitive field."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ORIGIN = (0, 0, 0, 0)
AXES = np.eye(4, dtype=int)


def operators():
    # Coordinates are Euclidean time and the three space coordinates.
    offsets = {ORIGIN}
    for e in AXES:
        offsets.update([tuple(e), tuple(-e)])
    for a in (-1, 1):
        for b in (-1, 1):
            offsets.add(tuple(a*AXES[1] + b*AXES[2]))
    offsets = sorted(offsets)
    dim = len(offsets)
    shifts = []
    laplace = np.zeros((dim, dim))
    laplace[offsets.index(ORIGIN), offsets.index(ORIGIN)] = -8
    for e in AXES:
        grad = np.zeros(dim)
        for side in (-1, 1):
            i = offsets.index(tuple(side*e))
            grad[i] = side/2
            laplace[i, i] = 1.
        shifts.append(grad)
    shear = (np.outer(shifts[1], shifts[2]) + np.outer(shifts[2], shifts[1]))/2
    shear_improvement = np.zeros_like(shear)
    for a in (-1, 1):
        for b in (-1, 1):
            i = offsets.index(tuple(a*AXES[1] + b*AXES[2]))
            shear_improvement[i, i] = -a*b/4
    trace = -sum(np.outer(g, g) for g in shifts)
    return np.array(offsets), shear, shear_improvement, trace, 3*laplace


def observables(propagators):
    _, shear, ds, trace, dt = operators()
    results = {}
    for r, cov in propagators.items():
        def correlate(op):
            return 2*np.sum(op*(cov @ op @ cov.T)) * (6*math.pi**4*r**8)
        row = {}
        for xi in (0., 1/6, 1/3):
            raw = correlate(shear + xi*ds)
            tr = correlate(trace + xi*dt)
            row[f"{xi:.6f}"] = {"shear": raw, "trace": tr, "projected": raw-tr/72}
        results[str(r)] = row
    return results


def lattice(size, separations):
    offsets = operators()[0]
    delta = offsets[:, None, :] - offsets[None, :, :]
    # Sum all temporal frequencies of a finite isotropic four-torus analytically.
    transverse = 4*np.sin(math.pi*np.fft.fftfreq(size))**2
    last = 4*np.sin(math.pi*np.fft.rfftfreq(size))**2
    squared = transverse[:, None, None]+transverse[None, :, None]+last[None, None, :]
    omega = 2*np.arcsinh(np.sqrt(squared)/2)
    omega[0, 0, 0] = 1.
    residue = 1/(-np.expm1(-size*omega)*2*np.sinh(omega))
    propagators = {r: np.zeros(delta.shape[:2]) for r in separations}
    for time in (0, 1, 2):
        momentum = residue*(np.exp(-time*omega)+np.exp(-(size-time)*omega))
        # Only the constant four-dimensional mode is removed. Keep all other
        # temporal frequencies at zero spatial momentum (inverse cycle Laplacian).
        momentum[0, 0, 0] = (size**2-1)/(12*size) - time*(size-time)/(2*size)
        g = np.fft.irfftn(momentum, s=(size,)*3, axes=(0, 1, 2))
        pick = abs(delta[:, :, 0]) == time
        for r, cov in propagators.items():
            idx = delta[pick]
            cov[pick] = g[idx[:, 1] % size, idx[:, 2] % size, (r+idx[:, 3]) % size]
    return observables(propagators)


def infinite_lattice(order, separations):
    # Integrate the momentum parallel to the separation exactly. The remaining
    # cosines and positive weight refer to the three transverse momentum axes.
    nodes, weights = np.polynomial.legendre.leggauss(order)
    k = (nodes+1)*math.pi/2
    transform = (weights/2)*np.cos(np.arange(3)[:, None]*k)
    sh = np.sin(k/2)**2
    omega = 2*np.arcsinh(np.sqrt(sh[:, None, None]+sh[None, :, None]+sh[None, None, :]))
    residue = 1/(2*np.sinh(omega))
    offsets = operators()[0]
    delta = offsets[:, None, :] - offsets[None, :, :]
    propagators = {}
    for r in separations:
        cov = np.zeros(delta.shape[:2])
        for z in np.unique(r+delta[:, :, 3]):
            moments = np.einsum("ai,bj,ck,ijk->abc", transform, transform, transform,
                                residue*np.exp(-z*omega), optimize=True)
            pick = r+delta[:, :, 3] == z
            t, x, y = abs(delta[pick])[:, :3].T
            cov[pick] = moments[t, x, y]
        propagators[r] = cov
    return observables(propagators)


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k,v in obj.items()}
    return float(f"{obj:.7g}") if isinstance(obj, (float, np.floating)) else obj


def compute():
    finite = {str(size): lattice(size, (4, 8, 12, 16)) for size in (48, 80, 128)}
    points = (8, 16, 24, 32)
    continuum_window = infinite_lattice(84, points)
    repeat = infinite_lattice(64, points)
    drift = max(abs(continuum_window[str(r)][xi][k] - repeat[str(r)][xi][k])
                for r in points for xi in continuum_window[str(r)] for k in ("shear", "projected"))
    return {"finite_tori": finite, "infinite_lattice": continuum_window,
            "maximum_quadrature_drift_in_normalized_shear_or_projection": drift}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    path = HERE/"independent_results.json"
    result = rounded(compute())
    if parser.parse_args().check:
        assert json.loads(path.read_text(encoding="utf8")) == result
    else:
        path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print("3230 primitive scalar lattice and three local stress definitions checked")
