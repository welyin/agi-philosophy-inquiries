"""Finite-time flux ramp, full 153-state charged sheet. Run with NumPy."""
import argparse
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("round_3782", HERE / "../3782/check.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
HK = 6.62607015e-34 / 1.380649e-23


def read(path):
    return json.loads((HERE / path).read_text(encoding="utf8"))


class Pump:
    def __init__(self, config, base):
        self.sheet = old.ChargedSheet(*base["size"], config["chirality"])
        self.penalty = base["high_band_cost_V"]
        self.v_ghz = base["interaction_over_h_GHz"]
        sheet = self.sheet
        sites = sheet.sites
        lookup = {(r, s): j for j, (r, s) in enumerate(zip(sheet.r, sheet.s))}
        unused = set(range(len(lookup)))
        indices = []
        signs = []
        while unused:
            first = min(unused)
            r, s = sheet.r[first], sheet.s[first]
            ids, phases = [], []
            for power in range(sheet.ny):
                u = (r + power*sheet.nx) % sites
                v = (s + power*sheet.nx) % sites
                j = lookup[min(u, v), max(u, v)]
                ids.append(j)
                phases.append(1 if u < v else -1)
                unused.remove(j)
            indices.append(ids)
            signs.append(phases)
        self.ids = np.array(indices).T
        self.signs = np.array(signs).T

    def matrices(self, theta, phi):
        sh = self.sheet
        _, u = sh.orbital_frame(theta, phi)
        # Time-independent y gauge only; there is no moving x-gauge potential.
        u = np.exp(1j * phi * (np.arange(sh.sites)//sh.nx) / sh.ny)[:, None] * u
        one = self.penalty * (np.eye(sh.sites) - u @ u.conj().T)
        full = sh.pair_hamiltonian(one)
        np.fill_diagonal(full, full.diagonal() + sh.contact)
        # Sum Fourier columns on three-site translation orbits; H is invariant.
        terms = [self.signs[j][None, :] * full[np.ix_(self.ids[0], self.ids[j])]
                 for j in range(sh.ny)]
        return np.array([sum(np.exp(2j*np.pi*k*j/sh.ny)*terms[j] for j in range(sh.ny))
                         for k in range(sh.ny)])

    def frames(self, theta, phi):
        return np.linalg.eigh(self.matrices(theta, phi))


def propagate(pump, phi, direction, steps, durations, seed):
    """Track each of the 0/1/2 high-orbital manifolds, retain all transitions."""
    en, v = pump.frames(0., phi)
    state = [v.conj().transpose(0, 2, 1) @ seed for _ in durations]
    ranges = [np.flatnonzero(np.diff(np.rint(row/pump.penalty)))+1 for row in en]
    assert all(len(row) == 2 for row in ranges)
    for step in range(1, steps+1):
        theta = direction * np.pi * (1-np.cos(np.pi*step/steps))
        en1, v1 = pump.frames(theta, phi)
        overlap = v.conj().transpose(0, 2, 1) @ v1
        polar = np.zeros_like(overlap)
        for k, bounds in enumerate(ranges):
            for left, right in zip([0, *bounds], [*bounds, en.shape[1]]):
                sl = slice(left, right)
                a, _, bh = np.linalg.svd(overlap[k, sl, sl])
                polar[k, sl, sl] = a @ bh
        back = polar.conj().transpose(0, 2, 1)
        rotation = overlap @ back
        sine = (rotation-rotation.conj().transpose(0, 2, 1))/2
        square = sine @ sine
        # Principal log(rotation) = asinh(sine), through seventh order.
        cubic = square @ sine
        quint = square @ cubic
        conn = sine - cubic/6 + 3*quint/40 - 5*(square @ quint)/112
        middle = ((polar*en1[:, None, :]) @ back)/2
        ii = np.arange(en.shape[1])
        middle[:, ii, ii] += en/2
        for j, t in enumerate(durations):
            dt = 2*np.pi * pump.v_ghz*t/steps
            val, vec = np.linalg.eigh(dt*middle-1j*conn)
            state[j] = back @ (vec @ (np.exp(-1j*val)[:, :, None] *
                                 (vec.conj().transpose(0, 2, 1) @ state[j])))
        en, v = en1, v1
    return [v @ psi for psi in state]


def sector_data(pump, phi, temperatures):
    en, vec = pump.frames(0., phi)
    cut = en < pump.penalty/2
    counts = cut.sum(axis=1)
    # Magnetic x translation relates all three y blocks.
    assert (counts == 5).all() and max(np.ptp(en, axis=0)) < 1e-8
    beta = HK*pump.v_ghz*1e9 / np.array(temperatures)
    weights = np.exp(-(en-en.min())[:, :, None]*beta)
    weights /= weights.sum(axis=(0, 1))
    tail = weights[:, 5:].sum(axis=(0, 1))
    assert max(tail) < 1e-34
    return en, vec, weights[:, :5], tail


def signed_run(pump, phi, direction, mesh, d):
    temps, times = d["initial_temperatures_K"], d["durations_ns"]
    eps = d["transverse_derivative_offset_rad"]
    en, vec, wt, tail = sector_data(pump, phi, temps)
    seed = vec[:, :, :5]
    psi1 = propagate(pump, phi-eps, direction, mesh, times, seed)
    psi2 = propagate(pump, phi+eps, direction, mesh, times, seed)
    exact_centre = propagate(pump, phi, direction, mesh, times, seed)
    rows = {}
    for j, duration in enumerate(times):
        # + seam transport counts electrons along oriented hopping, abs charge e.
        qcols = (psi1[j].conj()*psi2[j]).sum(axis=1).imag/(2*eps)
        mid = exact_centre[j]
        assert np.max(abs((abs(mid)**2).sum(axis=1)-1)) < 1.e-9
        fin = abs(vec.conj().transpose(0, 2, 1) @ mid)**2
        work = ((en[:, :, None]-en[:, None, :5])*fin).sum(axis=1)
        # For fixed Phi the bottom multiplet has one state in each y-sector.
        for i, temperature in enumerate(temps):
            w = wt[:, :, i]
            p0 = w[:, 0].sum()
            p1 = (fin[:, 0]*w).sum()
            cost = (work*w).sum()
            assert cost > -1.e-8
            rows[f"{duration:g}ns_{temperature:g}K"] = {
                "charge_e": float((qcols*w).sum()),
                "work_over_h_Hz": float(cost*pump.v_ghz*1e9),
                "initial_triplet_probability": float(p0),
                "final_triplet_probability": float(p1),
                "net_outside_triplet_increase": float(p0-p1),
                "final_high_orbital_sector": float((fin[:, 5:].sum(axis=1)*w).sum()),
                "omitted_initial_probability": float(tail[i])}
    return rows


def run(d):
    pump = Pump(d, read(d["prior"]))
    result = {}
    snapshots = {}
    grids = d["mesh_steps"] + d["work_convergence_extension"]
    for mesh in grids:
        for phi, label in [(0., "0"), (np.pi, "pi")]:
            directions = [signed_run(pump, phi, sign, mesh, d) for sign in d["direction"]]
            for key, pos in directions[0].items():
                neg = directions[1][key]
                odd = (pos["charge_e"]-neg["charge_e"])/2
                outkey = f"y={label}_{key}"
                snapshots.setdefault(outkey, {})[str(mesh)] = {
                    "charge_odd_e": odd, "forward_work_over_h_Hz": pos["work_over_h_Hz"],
                    "forward_net_excitation": pos["net_outside_triplet_increase"]}
                result[outkey] = {"forward": pos, "reverse": neg, "charge_odd_e": odd,
                                  "charge_even_e": (pos["charge_e"]+neg["charge_e"])/2}
        print(f"3784 finite-pump grid {mesh} complete", flush=True)
    last, before = map(str, grids[-2:][::-1])
    delta = max(abs(row[last]["charge_odd_e"]-row[before]["charge_odd_e"])
                for row in snapshots.values())
    alt = dict(d, transverse_derivative_offset_rad=d["transverse_offset_crosscheck_rad"])
    eps_check = {}
    for phi, label in [(0., "0"), (np.pi, "pi")]:
        run1 = signed_run(pump, phi, 1, d["mesh_steps"][-1], alt)
        run2 = signed_run(pump, phi, -1, d["mesh_steps"][-1], alt)
        for key in run1:
            rk = f"y={label}_{key}"
            val = (run1[key]["charge_e"]-run2[key]["charge_e"])/2
            eps_check[rk] = val-snapshots[rk][str(d["mesh_steps"][-1])]["charge_odd_e"]
    delta_work = max(abs(row[last]["forward_work_over_h_Hz"]-row[before]["forward_work_over_h_Hz"])
                     for row in snapshots.values())
    return {"signed_finite_time": result, "mesh_sequence": snapshots,
            "last_mesh_max_charge_shift_e": delta, "derivative_step_difference_e": eps_check,
            "last_mesh_max_forward_work_shift_Hz": delta_work, "hardware": "model only"}


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, float):
        return float(f"{obj:.8g}")
    return obj


def close(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, (int, float)):
        return math.isclose(a, b, rel_tol=2e-4, abs_tol=3e-5)
    return a == b


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--check", action="store_true")
    opts = args.parse_args()
    conf = read("inputs.json")
    res = rounded(run(conf))
    assert res["last_mesh_max_charge_shift_e"] < conf["charge_target_numerical_agreement_e"]
    if opts.check:
        assert close(res, read("results.json"))
        print("3784 full finite-time pump reproduced")
    else:
        (HERE/"results.json").write_text(json.dumps(res, indent=2)+"\n", encoding="utf8")
