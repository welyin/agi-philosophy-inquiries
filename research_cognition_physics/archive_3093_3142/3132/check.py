"""Inter-sector stress exchange and an independent microscopic Ashkin-Teller chain."""
import argparse
import json
import math
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent


def exchange_spectrum(data):
    c = np.array(data["stress_norms_c"], float)
    ab, bc = data["pair_only_anomalous_dimensions"]
    vectors = np.array([[1., -1., 0.], [0., 1., -1.]]) / np.sqrt(c)
    u, v = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    mixing = ab*np.outer(u, u) + bc*np.outer(v, v)
    dims, modes = np.linalg.eigh(mixing)
    assert abs(dims[0]) < 1e-15
    protected = np.sqrt(c / np.sum(c))
    np.testing.assert_allclose(np.outer(modes[:, 0], modes[:, 0]),
                               np.outer(protected, protected), atol=1e-14)
    overlap = np.dot(u, v)
    split = math.sqrt((ab-bc)**2+4*ab*bc*overlap**2)
    np.testing.assert_allclose(dims[1:], [(ab+bc-split)/2, (ab+bc+split)/2])
    # Sector 1 to sector 3 spectral projections in normalized radial states.
    cross = modes[0, :]*modes[2, :]
    assert abs(sum(cross)) < 1e-14 and abs(np.dot(cross, dims)) < 1e-14
    expected_remote = ab*bc*u[0]*u[1]*v[1]*v[2]
    np.testing.assert_allclose(cross @ (dims**2), expected_remote)
    return {"anomalous_dimensions": [0., *dims[1:]], "relative_edge_cosine": overlap,
            "mass_squared_L_squared_leading": [0., *(data["boundary_dimension"]*dims[1:])],
            "sector1_sector3_spectral_projectors": cross.tolist(),
            "remote_second_spectral_moment": expected_remote,
            "same_unit_translation_massless_exchange_weight": 1/np.sum(c)}


def basis(size, mode, swap):
    """Columns are normalized translation and layer-exchange orbit sums, even spin flips."""
    end = 1 << size
    mask = end-1
    phases = np.exp(2j*np.pi*mode*np.arange(size)/size)
    labels = [i for i in range(end) if i.bit_count() % 2 == 0]
    lookup, reps, lengths = {}, [], []
    for a in labels:
        for b in labels:
            rep = (a, b)
            if rep in lookup:
                continue
            orbit = {}
            valid = True
            x, y = a, b
            for phase in phases:
                for state, value in (((x, y), phase), ((y, x), swap*phase)):
                    if state in orbit and abs(orbit[state]-value) > 1e-9:
                        valid = False
                    orbit[state] = value
                x = ((x << 1) & mask) | (x >> (size-1))
                y = ((y << 1) & mask) | (y >> (size-1))
            if valid:
                col = len(reps)
                reps.append(rep)
                lengths.append(len(orbit))
                for state, phase in orbit.items():
                    lookup[state] = (col, phase / math.sqrt(len(orbit)))
            else:
                for state in orbit:
                    lookup[state] = (-1, 0.)
    return reps, lengths, lookup


def chain_operator(size, mode, swap, coupling):
    reps, lengths, lookup = basis(size, mode, swap)
    rows, cols, entries = [], [], []
    for j, ((x, y), length) in enumerate(zip(reps, lengths)):
        diagonal = -2*size + 2*(x.bit_count()+y.bit_count())
        diagonal -= coupling*(size-2*(x^y).bit_count())
        neighbors = {j: complex(diagonal)}
        for site in range(size):
            bond = (1 << site) | (1 << ((site+1) % size))
            for xx, yy, weight in ((x^bond, y, -1), (x, y^bond, -1),
                                   (x^bond, y^bond, -coupling)):
                i, phase = lookup[xx, yy]
                if i >= 0:
                    neighbors[i] = neighbors.get(i, 0.)+weight*np.conj(phase)*math.sqrt(length)
        for i, value in neighbors.items():
            rows.append(i)
            cols.append(j)
            entries.append(value)
    return len(reps), np.array(rows), np.array(cols), np.array(entries)


def lowest_levels(operator, count):
    n, rows, cols, values = operator
    if n <= 240:
        matrix = np.zeros((n, n), complex)
        matrix[rows, cols] = values
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-12)
        return np.linalg.eigvalsh(matrix)[:count]
    def action(x):
        terms = values*x[cols]
        return (np.bincount(rows, weights=terms.real, minlength=n)
                + 1j*np.bincount(rows, weights=terms.imag, minlength=n))
    rng = np.random.default_rng(3132)
    start = rng.normal(size=n) + 1j*rng.normal(size=n)
    vectors = np.empty((n, min(95, n)), dtype=complex, order="F")
    vectors[:, 0] = start / np.linalg.norm(start)
    alphas, betas = [], []
    for j in range(vectors.shape[1]-1):
        current = vectors[:, j]
        residue = action(current)
        alphas.append(float(np.vdot(current, residue).real))
        subspace = vectors[:, :j+1]
        residue -= subspace @ (subspace.conj().T @ residue)
        beta = np.linalg.norm(residue)
        if j >= 25 and j % 5 == 0:
            projected = np.diag(alphas)+np.diag(betas, 1)+np.diag(betas, -1)
            energies, eig = np.linalg.eigh(projected)
            if max(beta*abs(eig[-1, :count])) < 1e-9:
                return energies[:count]
        betas.append(beta)
        vectors[:, j+1] = residue/beta
    raise ArithmeticError("Lanczos residual did not reach tolerance")


def finite_chain(size, coupling):
    ground, thermal = lowest_levels(chain_operator(size, 0, +1, coupling), 2)
    common = lowest_levels(chain_operator(size, 2, +1, coupling), 1)[0]
    relative = lowest_levels(chain_operator(size, 2, -1, coupling), 1)[0]
    x_t = 2*(thermal-ground)/(common-ground)
    x_minus = 2*(relative-ground)/(common-ground)
    return {"sites": size, "E_ground": ground, "E_thermal": thermal,
            "E_common_k2":common, "E_relative_k2":relative,
            "thermal_dimension_estimate":x_t, "relative_dimension_estimate":x_minus,
            "relative_prediction_from_finite_thermal": x_t + 1/x_t}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return float(format(x, ".9g"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    spectra = {}
    for g in data["chain_interactions"]:
        thermal = np.pi/(2*np.arccos(-g))
        spectra[str(g)] = {"continuum_thermal":thermal, "continuum_relative":thermal+1/thermal,
                           "rings":[finite_chain(n, g) for n in data["chain_sites"]]}
    result = rounded({"three_sectors":exchange_spectrum(data), "microscopic_chain":spectra})
    target = HERE/"results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == result
        print("3132 main OK")
    elif args.write:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(result, indent=2))
