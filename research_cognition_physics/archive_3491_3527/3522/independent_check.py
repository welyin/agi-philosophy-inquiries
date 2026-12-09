"""Fixed total angular momentum on a graph whose straight branch changes radius."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
C = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
assert (C["mass"], C["charge"], C["ring_radius"], C["chassis_inertia"]) == (1, 1, 1, 3)
B0 = C["stub_length_for_forward_reference"]
L = 2 * math.pi * math.sqrt(3/4)
SECTORS = [(1, 0), (0, 2/3)]
SLOPE = 0.6


def solve(ell, field, b, tilt, n, with_shapes=False):
    """Variational mass-lumped bond mesh, Dirichlet at terminal, covariant ring."""
    ns = round(n * B0 / L)  # keep node count fixed in endpoint derivatives
    dofs = n + ns - 1
    mass = np.zeros(dofs)
    matrix = np.zeros((dofs, dofs), complex)
    alpha = 2 * math.pi * (ell/4 + 3*field/8)
    base = (ell - field/2)**2 / 8
    hs = b / ns
    h = L / n
    for i in range(n):
        j = (i + 1) % n
        mass[i] += h
        matrix[i, i] += 1/h
        phase = np.exp(1j*alpha) if j == 0 else 1.
        matrix[i, j] -= phase/(2*h)
        matrix[j, i] -= phase.conjugate()/(2*h)

    def weight(s):
        return math.sqrt((3 + (1 + tilt*s)**2) / 4)

    for part in range(ns):
        u, v = part*hs, (part+1)*hs
        i = n + part - 1 if part else 0
        j = n + part if part < ns-1 else None
        conductance = weight((u+v)/2) / (2*hs)
        for node, coordinate in [(i, u), (j, v)]:
            if node is not None:
                w = weight(coordinate) * hs/2
                rho2 = (1 + tilt*coordinate)**2
                potential = (ell - field*rho2/2)**2 / (2*(3+rho2))
                mass[node] += w
                matrix[node, node] += conductance + w * (potential-base)
        if j is not None:
            matrix[i, j] -= conductance
            matrix[j, i] -= conductance
    normalized = matrix / np.sqrt(mass[:, None]*mass[None, :])
    if not with_shapes:
        return np.linalg.eigvalsh(normalized)[:3]
    energies, modes = np.linalg.eigh(normalized)
    modes = modes[:, :3] / np.sqrt(mass)[:, None]
    derivative_at_cap = (-4*modes[-1] + modes[-2]) / (2*hs)
    forces = weight(b) * np.abs(derivative_at_cap)**2 / 2
    u = hs * np.arange(1, ns)
    mean_u = hs * np.sum(u[:, None] * np.abs(modes[n:])**2, axis=0)
    return energies[:3], forces, mean_u


def evaluate():
    data = []
    coarse = {}
    for slope in (0., SLOPE):
        rows = []
        for ell, field in SECTORS:
            (e1, f1, mean) = solve(ell, field, B0, slope, 180, True)
            (e2, f2, _) = solve(ell, field, B0, slope, 360, True)
            coarse[(slope, ell)] = mean
            e3 = solve(ell, field, B0, slope, 720)
            fine = e3 + (e3-e2)/3
            h = 0.002
            fnum = (solve(ell, field, B0-h, slope, 360)-solve(ell, field, B0+h, slope, 360))/(2*h)
            assert max(abs(fnum-f2)) < 0.00015
            assert max(abs((e2+(e2-e1)/3)-fine)) < 0.000004
            rows.append({"sector_ell": ell, "B": field, "relative_levels": fine,
                         "cap_outward_force": fnum, "extrapolation_crosscheck": max(abs((e2+(e2-e1)/3)-fine))})
        dif = rows[0]["relative_levels"]-rows[1]["relative_levels"]
        force_dif = rows[0]["cap_outward_force"]-rows[1]["cap_outward_force"]
        if slope:
            assert max(dif) < -0.001 and min(dif) > (1-(1+slope*B0)**2)/18
        else:
            assert max(abs(dif)) < 1e-9
        data.append({"radial_slope": slope, "sectors": rows, "signed_relative_level_difference": dif,
                     "signed_force_difference": force_dif,
                     "spectroscopy_gap_difference_2_minus_1": dif[1]-dif[0]})
    h = .002
    def delta(s):
        return solve(1, 0, B0, s, 180)-solve(0, 2/3, B0, s, 180)
    fd = (delta(h)-delta(-h))/(2*h)
    operator = -coarse[(0., 1)]/9
    assert max(abs(fd-operator)) < 1e-7
    return {"tilt_cases": data, "at_axial_point": {"tilt_derivative_of_difference": fd,
            "local_probability_weighted_prediction": operator}}


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, np.ndarray)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 8) + 0.
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    actual = clean(evaluate())
    path = HERE / "independent_results.json"
    if args.check:
        saved = json.loads(path.read_text(encoding="utf-8"))
        def compare(a, b):
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
            if isinstance(a, list):
                return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
            return math.isclose(a, b, abs_tol=3e-8)
        assert compare(actual, saved)
        print("3522 independent OK")
    else:
        path.write_text(json.dumps(actual, indent=2)+"\n", encoding="utf-8")
