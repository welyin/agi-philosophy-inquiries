"""Direct ground-state entropy of finite pixel patches adjoining a half-box."""
import argparse
import json
import math
import os
import importlib.util
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))


def stiffness(size, mass):
    lap = 4*np.sin(np.pi*np.arange(size)/size)**2
    # D4-symmetric transverse Fourier sectors solve the same normal block.
    modes = np.minimum(np.arange(size), (-np.arange(size)) % size)
    a, b = np.meshgrid(modes, modes, indexing="ij")
    sector = np.sort(np.stack([a.ravel(), b.ravel()], axis=1), axis=1)
    unique, inverse = np.unique(sector, return_inverse=True, axis=0)
    k2 = mass**2 + lap[unique[:, 0], None] + lap[unique[:, 1], None] + lap
    w = np.sqrt(k2*(1+k2/4))
    return w, inverse.reshape(size, size)


def modal_data(size, mass):
    w, inverse = stiffness(size, mass)
    x = np.fft.ifft(0.5/w, axis=1).real
    p = np.fft.ifft(0.5*w, axis=1).real
    slab = np.arange(size//2)
    delta = (slab[:, None] - slab) % size
    edge = (size//2-slab) % size
    chol = np.linalg.cholesky(x[:, delta])
    trans = chol.transpose(0, 2, 1)
    spectral, basis = np.linalg.eigh(trans @ p[:, delta] @ chol)
    rotate = basis.transpose(0, 2, 1)
    a = (rotate @ np.linalg.solve(chol, x[:, edge, None]))[:, :, 0]
    b = (rotate @ trans @ p[:, edge, None])[:, :, 0]
    assert spectral.min() > .25-1e-12
    return x[:, 0], p[:, 0], spectral, a, b, inverse


def conditional_plane(data, z):
    x, p, nu2, a, b, inverse = data
    denom = nu2-z*z
    xx = x-(nu2*a*a/denom).sum(axis=1)
    pp = p-(b*b/denom).sum(axis=1)
    xp = z*(1+(a*b/denom).sum(axis=1))
    return np.fft.ifft2(np.stack((xx[inverse], xp[inverse], pp[inverse])),
                        axes=(1, 2)).real


def patch_matrix(plane, dx, sites):
    sites = np.array(sites, dtype=int)
    if sites.ndim == 1:
        sites = np.column_stack([np.zeros(len(sites), dtype=int), sites])
    deltas = sites[:, None, :] - sites[None, :, :]
    xx, xp, pp = plane[:, dx+deltas[:, :, 0], deltas[:, :, 1]]
    return np.block([[xx, xp], [xp, pp]])


def integrands(plane, separations, sites):
    local = patch_matrix(plane, 0, sites)
    chol = np.linalg.cholesky(local)
    out = []
    for r in separations:
        cross = patch_matrix(plane, r, sites)
        half = np.linalg.solve(chol, cross)
        normalized = np.linalg.solve(chol, half.T).T
        squared = np.linalg.svd(normalized, compute_uv=False)**2
        assert squared.max() < 1
        out.append(-np.log1p(-squared).sum())
    return np.array(out)


def calculate(data, separations, patches, order):
    u, weights = np.polynomial.legendre.leggauss(order)
    u, weights = (u+1)/2, weights/2
    total = np.zeros((len(patches), len(separations)))
    for y, weight in zip(u, weights):
        z = 0.5*(1-y*y)
        plane = conditional_plane(data, z)
        for i, sites in enumerate(patches.values()):
            total[i] += weight*y*integrands(plane, separations, sites)
    return total


def continuum_pixel_kernel(r, sites):
    # Infinitesimal-height, delta-area markers; comparison, not lattice inputs.
    return sum((r*r+(a-b)**2)**-3 for a in sites for b in sites) * 2/(15*math.pi**2)


def square_kernel(aspect, order):
    """Unit-square convolution, unit height, pure CFT shape derivative."""
    x, w = np.polynomial.legendre.leggauss(order)
    q = (x+1)/2
    half_weights = w*(1-q)/2
    xy = np.concatenate([-q, q])
    wt = np.tile(half_weights, 2)
    distance2 = (aspect+xy[:, None])**2+xy**2
    return 2/(15*math.pi**2) * (wt @ (distance2**-3) @ wt)


def test_square(config, low, high):
    data = modal_data(config["L"], config["m"])
    aspect = config["center_separation_over_width"]
    kernel = square_kernel(aspect, 24)
    assert np.isclose(kernel, square_kernel(aspect, 32), atol=1e-14, rtol=0)
    calibration = CFG["square_same_box_stress_calibration_distance"]
    stress = same_box_stress(config["L"], config["m"], [calibration])[str(calibration)]
    measured = stress["improved_trace_projection"]
    rows = {}
    for width in config["widths"]:
        patch = [(x,y) for x in range(width) for y in range(width)]
        def value(order):
            return calculate(data, [width*aspect], {"square": patch}, order)[0,0]
        coarse, fine = value(low), value(high)
        rows[str(width)] = {"direct_CMI": fine, "shape_derivative_reference": kernel/width**2,
                            "direct_over_shape_derivative": fine*width**2/kernel,
                            "direct_over_same_box_stress_shape_prediction": fine*width**2/(kernel*measured),
                            "relative_order_drift": abs(coarse/fine-1)}
    return {"calibration_stress": stress, "widths": rows}


def same_box_stress(size, mass, distances):
    old = importlib.util.spec_from_file_location("operators_3230", HERE.parent/"3230"/"independent_check.py")
    previous = importlib.util.module_from_spec(old)
    old.loader.exec_module(previous)
    points, shear, correction, trace, laptrace = previous.operators()
    zero = np.flatnonzero(np.all(points == 0, axis=1))[0]
    trace[zero, zero] -= 2*mass**2
    delta = points[:, None, :] - points[None, :, :]
    k = 4*np.sin(math.pi*np.fft.fftfreq(size))**2
    k2 = mass**2 + k[:, None, None]+k[None, :, None]+k
    om = 2*np.arcsinh(np.sqrt(k2)/2)
    covariances = {r: np.zeros(delta.shape[:2]) for r in distances}
    for time in (0,1,2):
        propagator = np.fft.ifftn(np.exp(-time*om)/(2*np.sinh(om))).real
        mask = abs(delta[:,:,0]) == time
        offsets = delta[mask]
        for r, cov in covariances.items():
            cov[mask] = propagator[offsets[:,1], offsets[:,2], (r+offsets[:,3])%size]
    out = {}
    for r, cov in covariances.items():
        def correlate(op):
            return 12*math.pi**4*r**8*np.sum(op*(cov @ op @ cov.T))
        raw, theta = correlate(shear), correlate(trace)
        improved, improved_trace = correlate(shear+correction/6), correlate(trace+laptrace/6)
        out[str(r)] = {"canonical_shear": raw, "canonical_trace_projection": raw-theta/72,
                       "improved_shear": improved, "improved_trace_projection": improved-improved_trace/72}
    return out


def compute():
    sep = CFG["separations"]
    patches = CFG["patches_along_y"]
    low, high = CFG["integration_orders"]
    ref = CFG["reference_case"]
    out = {}
    diagnostics = {}
    for case in CFG["cases"]:
        size, m = case["L"], case["m"]
        data = modal_data(size, m)
        s1 = calculate(data, sep, patches, low)
        s2 = calculate(data, sep, patches, high)
        drift = abs(s1/s2-1).max()
        rows = {p: {str(r): val for r, val in zip(sep, values)}
                for p, values in zip(patches, s2)}
        out[f"L{size}_m{m}"] = {"CMI": rows, "largest_order_relative_drift": drift}
        if case == ref:
            j = sep.index(CFG["calibration_r"])
            k = sep.index(CFG["heldout_r"])
            for (p, sites), values in zip(patches.items(), s2):
                template = np.array([continuum_pixel_kernel(r, sites) for r in sep])
                rough = values[j]*template[k]/template[j]
                diagnostics[p] = {
                    "CMI_over_unit_point_displacement_continuum": dict(zip(map(str, sep), values/template)),
                    "holdout_predicted_from_near_by_continuum_point_shape": rough,
                    "holdout_direct_over_prediction": values[k]/rough,
                    "effective_decay_exponent_near_to_holdout": np.log(values[j]/values[k])/np.log(sep[k]/sep[j])}
            diagnostics["dimers_relative_to_four_single_pixels_at_holdout"] = {
                p: s2[i,k]/(4*s2[0,k]) for i,p in enumerate(patches) if i}
    small = CFG["direct_entropy_comparison"]
    data = modal_data(small["L"], small["m"])
    check = calculate(data, small["separations"], {"pixel": [0]}, high)[0]
    return {"cases": out, "reference_comparisons": diagnostics,
            "square_scaling": test_square(CFG["square_scaling"], low, high),
            "square_regulator_checks": {f"L{c['L']}_m{c['m']}": test_square(c, low, high)
                                         for c in CFG["square_regulator_checks"]},
            "reference_box_stress_relative_to_massless_continuum": same_box_stress(ref["L"], ref["m"], sep),
            "small_box_single_pixel": dict(zip(map(str, small["separations"]), check))}


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k,v in obj.items()}
    return float(f"{obj:.8g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    results = rounded(compute())
    dest = HERE/"results.json"
    if parser.parse_args().check:
        saved = json.loads(dest.read_text(encoding="utf8"))
        def verify(a, b):
            if isinstance(a, dict):
                assert a.keys() == b.keys()
                for k in a:
                    verify(a[k], b[k])
            else:
                assert np.isclose(a, b, atol=2e-12, rtol=1e-6), (a, b)
        verify(results, saved)
    else:
        dest.write_text(json.dumps(results, indent=2)+"\n", encoding="utf8")
    print("3232: restricted covariance, Schur entropy integral and held-out shapes checked")
