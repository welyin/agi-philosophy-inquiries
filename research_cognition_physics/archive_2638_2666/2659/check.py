"""Calculate an oriented boundary Weyl flux from the shapes of six bundles of light rays."""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
PARAMS = json.loads((BASE / "inputs.json").read_text(encoding="utf-8"))
spec = importlib.util.spec_from_file_location("null_cut", BASE.parent / "2657/check.py")
cut = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cut)
METRIC = np.diag([-1., 1., 1., 1.])
I4 = range(4)
INDICES = list(itertools.product(I4, repeat=4))


def algebraic_curvature(E, B):
    # Antisymmetric index pairs (i,0), followed by the three positively oriented spatial pairs.
    pairs = [(1, 0), (2, 0), (3, 0), (2, 3), (3, 1), (1, 2)]
    matrix = np.block([[E, B], [B, -E]])
    tensor = np.zeros((4, 4, 4, 4))
    for i, (a, b) in enumerate(pairs):
        for j, (c, d) in enumerate(pairs):
            for aa, bb, sign1 in ((a, b, 1), (b, a, -1)):
                for cc, dd, sign2 in ((c, d, 1), (d, c, -1)):
                    tensor[aa, bb, cc, dd] = sign1 * sign2 * matrix[i, j]
    assert np.max(abs(np.einsum("ac,abcd->bd", METRIC, tensor))) < 1e-12
    return tensor


def spot_readings(tensor):
    values = []
    for axis in range(3):
        p, q = 1 + (axis + 1) % 3, 1 + (axis + 2) % 3
        for sign in (1, -1):
            ray = np.array([1., 0., 0., 0.])
            ray[1 + axis] = sign
            optical = np.einsum("aibj,i,j->ab", tensor, ray, ray)
            values.extend(((optical[p, p] - optical[q, q]) / 2, optical[p, q]))
    return np.asarray(values)


def current(tensor):
    return METRIC.diagonal() * (tensor[:, 0, 1, 0] + tensor[:, 2, 1, 2])


def calibration():
    unit = np.eye(3)
    basis = [np.diag([1., -1., 0.]) / np.sqrt(2), np.diag([1., 1., -2.]) / np.sqrt(6)]
    for i, j in ((0, 1), (1, 2), (2, 0)):
        mat = np.outer(unit[i], unit[j])
        basis.append((mat + mat.T) / np.sqrt(2))
    zero = np.zeros((3, 3))
    tensors = [algebraic_curvature(e, zero) for e in basis] + [algebraic_curvature(zero, b) for b in basis]
    read = np.column_stack([spot_readings(t) for t in tensors])
    flux = np.column_stack([current(t) for t in tensors])
    decode = flux @ np.linalg.pinv(read)
    assert np.max(abs(decode @ read - flux)) < 1e-12
    # For a given oriented pair of box faces we only need its component of J.
    # Exhaust all one-, then two-channel subsets of this registered screen menu.
    sparse = np.zeros_like(decode)
    labels = [axis + sign + channel for axis in "xyz" for sign in ("+", "-")
              for channel in ("plus", "cross")]
    chosen = []
    for face, target in enumerate(flux):
        for count in (1, 2):
            candidates = []
            for subset in itertools.combinations(range(len(read)), count):
                rows = read[list(subset)]
                coefficients = np.linalg.lstsq(rows.T, target, rcond=None)[0]
                if np.max(abs(coefficients @ rows - target)) < 1e-11:
                    candidates.append((sum(abs(coefficients)), subset, coefficients))
            if candidates:
                _, subset, coefficients = min(candidates, key=lambda item: (round(item[0], 10), item[1]))
                sparse[face, list(subset)] = coefficients
                chosen.append({labels[i]: round(float(v), 9) for i,v in zip(subset,coefficients)})
                break
        else:
            raise AssertionError("face not accessible by two registered screen components")
    assert np.max(abs(sparse @ read - flux)) < 1e-11
    return sparse, np.linalg.svd(read, compute_uv=False), chosen


def curvature_from_metric(wave, h):
    riem = np.empty((4, 4, 4, 4), complex)
    for a, b, c, d in INDICES:
        riem[a, b, c, d] = (-wave[b]*wave[c]*h[a,d] - wave[a]*wave[d]*h[b,c]
                             + wave[b]*wave[d]*h[a,c] + wave[a]*wave[c]*h[b,d]) / 2
    ric = np.einsum("ac,abcd->bd", METRIC, riem)
    schouten = (ric - METRIC * np.sum(METRIC * ric) / 6) / 2
    weyl = riem.copy()
    for a, b, c, d in INDICES:
        weyl[a,b,c,d] -= (METRIC[a,c]*schouten[b,d] - METRIC[a,d]*schouten[b,c]
                          - METRIC[b,c]*schouten[a,d] + METRIC[b,d]*schouten[a,c])
    return riem, ric, weyl


def shear_multiplier(wave):
    s = (cut.NODES + 1) / 2
    kdot = [wave[0] + sign * wave[axis] for axis in (1,2,3) for sign in (1,-1)]
    tri = np.exp(1j * PARAMS["shear_length_over_L"] * np.outer(kdot, s)) @ (cut.WEIGHTS * (1-s))
    # Add both a ramp and its reflected version on each direction for a common centered kernel.
    return float(np.prod(abs(tri)**2))


def stress_fourier(m, n):
    count = 24
    xy = np.arange(count) / count
    x, y = np.meshgrid(m * np.pi * xy, n * np.pi * xy, indexing="ij")
    ez = np.sin(x) * np.sin(y)
    bx = n / np.hypot(m,n) * np.sin(x) * np.cos(y)
    by = -m / np.hypot(m,n) * np.cos(x) * np.sin(y)
    rho = (ez**2 + bx**2 + by**2) / 2
    T = np.zeros((count,count,4,4))
    T[:,:,0,0] = rho
    T[:,:,1,1] = rho - bx**2
    T[:,:,2,2] = rho - by**2
    T[:,:,3,3] = rho - ez**2
    T[:,:,1,2] = T[:,:,2,1] = -bx*by
    fourier = np.fft.fft2(T, axes=(0,1)) / count**2
    w = 2 * np.pi * np.fft.fftfreq(count, 1/count)
    for i, j in zip(*np.where(np.max(abs(fourier),axis=(2,3)) > 1e-13)):
        if i or j:
            yield np.array([0., w[i], w[j], 0.]), fourier[i,j]


def boundary_flux(wave, currents):
    widths = np.diff(cut.BOX,axis=1).ravel()
    # Current test modes have no z dependence. z faces cancel for them, yet are kept in the apparatus/error budget.
    return 2 * widths[1] * sum(currents[i] * cut.box_face_difference(wave[:3], i) / widths[i] for i in range(3))


def mode_test(m, n, decode):
    total, matter = 0j, 0j
    for wave, T in stress_fourier(m,n):
        assert np.max(abs(wave @ METRIC @ T)) < 1e-12
        h = 2 * T / np.dot(wave, wave)
        riem, ric, W = curvature_from_metric(wave, h)
        assert np.max(abs(ric-T)) < 1e-12
        spots = spot_readings(riem)
        assert np.max(abs(spots-spot_readings(W))) < 1e-12
        assert np.max(abs(decode @ spots-current(W))) < 1e-12
        observed = boundary_flux(wave, decode @ spots)
        rays = np.column_stack([cut.NULL, np.zeros(8)])
        source = cut.witness(wave[:3], np.einsum("ia,ab,ib->i", rays,T,rays))
        assert abs(observed-source) < 2e-12
        window = cut.multiplier(wave[:3]) * shear_multiplier(wave)
        total += window * observed
        matter += window * source
    assert abs(total-matter) < 2e-12
    return round(float(total.real),10)


def compute():
    decode, singular, chosen = calibration()
    wave = np.array([2., -2., 0., 0.])
    riemann, ric, W = curvature_from_metric(wave, np.diag([0.,0.,1.,-1.]))
    assert np.max(abs(ric)) < 1e-12
    free = spot_readings(riemann)
    assert np.max(abs(free)) > 0 and abs(boundary_flux(wave, decode @ free)) < 1e-12
    widths = np.append(np.diff(cut.BOX,axis=1).ravel(), PARAMS["z_width_over_L"])
    noise = 4 * widths[1] * np.sum(np.abs(decode).sum(axis=1)/widths)
    return {"round":2659, "TM210_signed_shear_flux":mode_test(2,1,decode),
            "TM120_signed_shear_flux":mode_test(1,2,decode),
            "currents_from_screen_channels":chosen, "tomography_rank":int(sum(singular > 1e-10)), "largest_to_smallest_singular_value":round(float(singular[0]/singular[-1]),10),
            "face_current_decoder_row_l1":np.round(abs(decode).sum(axis=1),10).tolist(),
            "flux_error_per_unit_shear_error":round(float(noise),10),
            "vacuum_wave_max_local_shear":round(float(np.max(abs(free))),10),
            "vacuum_wave_box_flux":0.}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    data = compute()
    encoded = json.dumps(data,sort_keys=True,indent=2)+"\n"
    path = BASE / "results.json"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise SystemExit("2659 replay differs")
    else:
        path.write_text(encoded,encoding="utf-8")
    print("2659 main", hashlib.sha256(encoded.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
