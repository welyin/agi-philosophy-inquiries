"""Resolve mass and potential scale by two distinct wells; check a quartic kinetic rival."""
import argparse
import functools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Wells:
    def __init__(self, cfg, source, wall, step, eta):
        self.x = np.arange(-wall + step, 0, step)
        n = len(self.x)
        t0 = (cfg["hbar_square_over_twice_free_mass_meV_nm2"]
              / (cfg["reference_mass_in_free_masses"] * step**2))
        kinetic = t0 * (2*np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1))
        self.free = kinetic + eta * (kinetic @ kinetic)
        self.profiles = []
        for key in cfg["train_fields"] + [cfg["held_out_field"]]:
            v = 1000 * np.interp(self.x, source["y_nm"], source[key])
            self.profiles.append(v - v.min())
        self.diag = np.diag_indices(n)

    def matrix(self, field, q):
        h = self.free.copy()
        h[self.diag] += q * self.profiles[field]
        return h

    def energies(self, q):
        return np.array([np.linalg.eigvalsh(self.matrix(j, q))[:4] for j in range(3)])

    def dipoles(self, q):
        _, states = np.linalg.eigh(self.matrix(2, q))
        positions = states[:, :4].T @ (self.x[:, None] * states[:, :4])
        return {"from_ground": list(np.abs(positions[0, 1:4])),
                "consecutive": list(np.abs(np.diag(positions, 1)))}


def central(wells, targets, q_range):
    def mismatch(q):
        energy = wells.energies(q)
        gaps = energy[:, 1] - energy[:, 0]
        return gaps[0] / gaps[1] - targets[0] / targets[1]
    lo, hi = q_range
    assert mismatch(lo) < 0 and mismatch(hi) > 0
    for _ in range(46):
        mid = (lo + hi) / 2
        if mismatch(mid) < 0:
            lo = mid
        else:
            hi = mid
    q = (lo + hi) / 2
    energy = wells.energies(q)
    gaps = energy[:, 1:] - energy[:, :1]
    a = targets[0] / gaps[0, 0]
    assert np.max(np.abs(a * gaps[:2, 0] - targets)) < 1e-8
    return {"q": q, "kinetic_scale": a, "potential_scale": a*q,
            "held_gaps_meV": list(a * gaps[2]), "adjacent_gaps_meV": list(a*np.diff(energy[2])),
            "held_dipole_nm": wells.dipoles(q)}


def interval_cover(cfg, wells, targets):
    """Min–max lower/upper bound via endpoint spectra, including between grid points."""
    depth = cfg["dyadic_subdivision_depth"]
    cells = 2**depth
    qmin, qmax = cfg["q_interval"]
    amin, amax = cfg["kinetic_scale_interval"]
    tol = cfg["energy_padding_meV"]
    qpoint = lambda i: qmin + i * (qmax-qmin) / cells
    @functools.lru_cache(maxsize=None)
    def spectrum(i):
        return wells.energies(qpoint(i))
    rows = {}
    for err in cfg["training_energy_halfwidths_meV"]:
        selected = []
        def visit(l, r):
            left, right = spectrum(l), spectrum(r)
            small = left[:, 1:] - right[:, :1] - 2*tol
            large = right[:, 1:] - left[:, :1] + 2*tol
            low = max(amin, np.max((targets - err) / large[:2, 0]))
            high = min([amax] + [(t + err) / g for t, g in zip(targets, small[:2, 0]) if g > 0])
            if low > high:
                return
            if r - l > 1:
                m = (l + r) // 2
                visit(l, m)
                visit(m, r)
                return
            adjacent_low = max(0, left[2, 3] - right[2, 2] - 2*tol)
            adjacent_high = right[2, 3] - left[2, 2] + 2*tol
            selected.append(([qpoint(l), low, qpoint(l)*low, *list(low*np.maximum(0, small[2])), low*adjacent_low],
                             [qpoint(r), high, qpoint(r)*high, *list(high*large[2]), high*adjacent_high]))
        visit(0, cells)
        bounds = np.array(selected)
        assert len(bounds) > 0
        lower, upper = bounds[:, 0].min(axis=0), bounds[:, 1].max(axis=0)
        box = dict(zip(["q", "kinetic_scale", "potential_scale", "gap1", "gap2", "gap3", "gap23"],
                       np.stack([lower, upper], axis=-1).tolist()))
        mass = cfg["reference_mass_in_free_masses"]
        box["mass_ratio"] = [mass / upper[1], mass / lower[1]]
        rows[str(err)] = box
    return rows


def calculate(cfg):
    source = read(HERE / cfg["profile_archive"])
    wall, step = cfg["nominal_mesh_wall_step_nm"]
    base = Wells(cfg, source, wall, step, 0)
    nom = base.energies(1.0)
    targets = nom[:2, 1] - nom[:2, 0]
    all_meshes = [cfg["nominal_mesh_wall_step_nm"], *cfg["additional_meshes_wall_step_nm"]]
    rows = []
    for wall, step in all_meshes:
        for eta in cfg["positive_quartic_coefficients_per_meV"]:
            w = Wells(cfg, source, wall, step, eta)
            rows.append({"wall_nm": wall, "step_nm": step, "eta_per_meV": eta,
                         "central_fit": central(w, targets, cfg["q_interval"]),
                         "intervals": interval_cover(cfg, w, targets)})
    summaries = {}
    for err in cfg["training_energy_halfwidths_meV"]:
        summary = {}
        for eta in cfg["positive_quartic_coefficients_per_meV"]:
            boxes = [r["intervals"][str(err)] for r in rows if r["eta_per_meV"] == eta]
            summary[str(eta)] = {key: [min(b[key][0] for b in boxes), max(b[key][1] for b in boxes)]
                                 for key in boxes[0]}
        core, rival = summary["0.0"], summary["0.1"]
        extra = cfg["held_line_reading_halfwidth_meV"]
        separation = {key: rival[key][0] - core[key][1] - 2*extra for key in ("gap1", "gap2", "gap3", "gap23")}
        assert separation["gap3"] > 0 and separation["gap23"] > 0
        summaries[str(err)] = {"envelope_over_tested_meshes": summary, "net_separation_meV": separation}
    return {"synthetic_training_centers_meV": list(targets),
            "synthetic_training_THz": list(targets / cfg["h_meV_ps"]),
            "fixed_domain_covers": rows, "summary": summaries}


def matches(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(matches(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(matches(a, b) for a, b in zip(x, y))
    return math.isclose(x, y, rel_tol=2e-8, abs_tol=2e-8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate(read(HERE/"independent_inputs.json"))
    target = HERE/"independent_results.json"
    if args.check:
        if not matches(result, read(target)):
            raise SystemExit("stored result differs")
        print("3806 independent two-well calibration and intervals verified")
    else:
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
