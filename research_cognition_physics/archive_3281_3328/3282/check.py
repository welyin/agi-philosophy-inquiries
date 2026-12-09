"""Integer-defect bound and free-boundary photon baseline in one Villain box."""
import argparse
import json
from itertools import combinations, product
from math import exp, expm1, log1p, pi, prod
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
BETA = CFG["beta"]


class PathSpectrum:
    def __init__(self, count):
        mode = np.arange(count)
        positions = np.arange(count)[:, None]
        self.eigen = (2 * np.sin(pi * mode / (2*count)))**2
        self.site = np.sqrt(2/count) * np.cos(pi/count * (positions + .5) * mode)
        self.site[:, 0] = 1/np.sqrt(count)
        # Entry 0 of an edge vector is padded with zero; there is no harmonic edge on an interval.
        self.edge = np.sqrt(2/count) * np.sin(pi/count * (positions[:-1] + 1) * mode)

    def difference(self, start, length):
        return self.site[start] - self.site[start+length]

    def segment(self, start, length):
        return self.edge[start:start+length].sum(axis=0)


class Box:
    def __init__(self, counts):
        self.axes = [PathSpectrum(n) for n in counts]
        spectrum = self.axes[0].eigen
        for axis in self.axes[1:]:
            spectrum = spectrum[..., None] + axis.eigen
        spectrum.flat[0] = np.inf
        np.reciprocal(spectrum, out=spectrum)
        self.green = spectrum

    def rectangle_kernels(self, anchor):
        # Collapse common spectator dimensions first for every rectangle in the x,t plane.
        _, y, z, _ = anchor
        _, yaxis, zaxis, _ = self.axes
        return np.einsum("ijkt,j,k->it", self.green, yaxis.site[y]**2, zaxis.site[z]**2)

    def rectangle_norm(self, kernel, anchor, r, t):
        x, _, _, tau = anchor
        xaxis, _, _, taxis = self.axes
        return (xaxis.segment(x, r)**2 @ kernel @ taxis.difference(tau, t)**2
                + xaxis.difference(x, r)**2 @ kernel @ taxis.segment(tau, t)**2)

    def flux_observations(self, anchor, separations):
        x, y, z, tau = anchor
        ax, ay, az, at = self.axes
        weights = ((ax.segment(x, 1)**2, ay.difference(y, 1)**2),
                   (ax.difference(x, 1)**2, ay.segment(y, 1)**2))
        spectral = sum(np.einsum("ijkt,i,j,k->t", self.green, wx, wy, az.site[z]**2)
                       for wx, wy in weights)
        a = at.site[tau]
        rows = {}
        for delta in separations:
            b = at.site[tau+delta]
            norm_plus = spectral @ (a+b)**2
            norm_minus = spectral @ (a-b)**2
            log_plus, log_minus = -norm_plus/(2*BETA), -norm_minus/(2*BETA)
            rows[str(delta)] = {"W_sum_gaussian": exp(log_plus), "W_difference_gaussian": exp(log_minus),
                                "sin_flux_covariance_gaussian": -.5*exp(log_minus)*expm1(log_plus-log_minus)}
        return rows


def dense_incidence_check():
    counts = CFG["dense_test_box"]
    anchor = tuple(CFG["dense_test_start"])
    r, t = CFG["dense_test_R_T"]
    points = list(product(*(range(n) for n in counts)))
    def advance(v, a, steps=1):
        return tuple(s + (steps if i == a else 0) for i, s in enumerate(v))
    edges = [(v, a) for v in points for a in range(4) if v[a]+1 < counts[a]]
    faces = [(v, a, b) for v in points for a, b in combinations(range(4), 2)
             if v[a]+1 < counts[a] and v[b]+1 < counts[b]]
    d0 = np.zeros((len(edges), len(points)))
    d1 = np.zeros((len(faces), len(edges)))
    for j, (v, a) in enumerate(edges):
        d0[j, points.index(v)] = -1
        d0[j, points.index(advance(v,a))] = 1
    for j, (v, a, b) in enumerate(faces):
        for key, sign in (((v,a),1), ((advance(v,a),b),1), ((advance(v,b),a),-1), ((v,b),-1)):
            d1[j, edges.index(key)] = sign
    surface = np.zeros(len(faces))
    for x, tau in product(range(r), range(t)):
        surface[faces.index((advance(advance(anchor,0,x),3,tau),0,3))] = 1
    current = d1.T @ surface
    assert not (d0.T @ current).any()
    value = current @ np.linalg.solve(d0 @ d0.T + d1.T @ d1, current)
    box = Box(counts)
    predicted = box.rectangle_norm(box.rectangle_kernels(anchor), anchor, r, t)
    np.testing.assert_allclose(value, predicted, rtol=1e-13)
    return value


def calculate():
    counts = CFG["box_vertex_counts_xyzt"]
    cubes = sum(prod(counts[i] - (i in dirs) for i in range(4)) for dirs in combinations(range(4), 3))
    z = exp(-2*pi**2*BETA / CFG["integer_defect_d2_norm_squared_upper"])
    # sum_{n >= 1} z^(n^2) <= z/(1-z^3). Avoid loss when 1+z rounds to 1.
    odds_bound = expm1(cubes * log1p(2*z/(1-z**3)))
    rel_bound = 2*odds_bound/(1+odds_bound)
    log_bound = -log1p(-rel_bound)
    box = Box(counts)
    anchor = CFG["rectangles_start_xyzt"]
    kernel = box.rectangle_kernels(anchor)
    # Spatial Neumann Green function is the t=0 mode of the same inverse spectrum.
    ax = box.axes[0]
    static_kernel = kernel[:, 0]
    rows = {}
    for r in CFG["force_holdout_R"]:
        energy = lambda length: (ax.difference(anchor[0], length)**2 @ static_kernel) / (2*BETA)
        static_force = energy(r+1) - energy(r)
        continuum = 1/(4*pi*BETA*r*(r+1))
        per_time = {}
        for t in CFG["force_temporal_extents"]:
            action = [box.rectangle_norm(kernel, anchor, w, h)/(2*BETA)
                      for w, h in ((r,t),(r,t+1),(r+1,t),(r+1,t+1))]
            creutz = action[3]-action[2]-action[1]+action[0]
            per_time[str(t)] = {"gaussian_loop_expectations_R_T__R_Tp1__Rp1_T__Rp1_Tp1": [exp(-s) for s in action],
                                "creutz_gaussian": creutz, "ratio_to_continuum": creutz/continuum,
                                "ratio_to_open_static": creutz/static_force}
            assert creutz > 4*log_bound
        rows[str(r)] = {"open_static_outward_work": static_force, "continuum_work": continuum, "by_T": per_time}
    flux = box.flux_observations(CFG["flux_plaquette_start_xyzt"], CFG["flux_temporal_separations"])
    assert all(row["sin_flux_covariance_gaussian"] > rel_bound for row in flux.values())
    return {"three_cells": cubes, "defect_odds_upper": odds_bound, "relative_W_error_upper": rel_bound,
            "absolute_creutz_error_upper": 4*log_bound, "absolute_flux_covariance_error_upper": rel_bound,
            "dense_open_box_J_green_J": dense_incidence_check(), "forces": rows, "flux": flux}


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return float(f"{value:.10g}") if isinstance(value, (float, np.floating)) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = clean(calculate())
    target = HERE / "results.json"
    if args.check:
        assert data == json.loads(target.read_text(encoding="utf-8"))
        print("3282 compact Villain Wilson, temporal flux and sector bound passed")
    else:
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
