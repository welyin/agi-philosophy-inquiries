"""Pinned two-electron density under a finite handover and its work certificate."""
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
spec = importlib.util.spec_from_file_location("sheet_3782", HERE/"../3782/check.py")
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
HK = 6.62607015e-34 / 1.380649e-23


def read(file):
    return json.loads((HERE/file).read_text(encoding="utf8"))


def prob_spectrum(energies, kelvin_per_v, temperature):
    w = np.exp(-(energies-energies.min())*kelvin_per_v/temperature)
    return w/w.sum()


def counts(prob, observable):
    dist = np.bincount(observable, weights=prob, minlength=int(observable.max())+1)
    return dist/dist.sum()


def tilted_bounds(equilibrium, allowance):
    """Sharp extreme mean at fixed classical KL budget, including endpoints."""
    base = np.asarray(equilibrium)
    values = np.flatnonzero(base > 0)
    logp = np.log(base[values])

    def at(s):
        logq = logp+s*values
        logz = np.logaddexp.reduce(logq)
        mean = np.exp(logq-logz) @ values
        return mean, max(0., s*mean-logz)

    bounds = []
    for sign, i in [(-1, 0), (1, -1)]:
        if allowance >= -logp[i]:
            bounds.append(float(values[i]))
            continue
        lo, hi = 0., 1.
        while at(sign*hi)[1] < allowance:
            hi *= 2
        for _ in range(64):
            middle = (lo+hi)/2
            if at(sign*middle)[1] < allowance:
                lo = middle
            else:
                hi = middle
        bounds.append(float(at(sign*hi)[0]))
    return bounds


def make_model(d, old):
    sheet = prior.ChargedSheet(*old["size"], d["chirality"])
    _, orbit = sheet.orbital_frame(*d["fixed_twists_rad"])
    h = old["high_band_cost_V"]*(np.eye(sheet.sites)-orbit @ orbit.conj().T)
    bare = sheet.pair_hamiltonian(h) + np.diag(sheet.contact)
    occ = ((sheet.r[:, None] == np.arange(sheet.sites)).astype(int)
           + (sheet.s[:, None] == np.arange(sheet.sites)).astype(int))
    a, b = [x+y*sheet.nx for x, y in [d["A"], d["B"]]]
    h_a = bare + np.diag(d["pin_amplitude_over_V"]*occ[:, a])
    delta = d["pin_amplitude_over_V"]*(occ[:, b]-occ[:, a])
    e_a, v_a = np.linalg.eigh(h_a)
    e_b, v_b = np.linalg.eigh(h_a+np.diag(delta))
    assert max(abs(e_b-e_a)) < 1e-10
    # The reference region is chosen from coordinates, before computing data.
    bx, by = d["B"]
    neighbours = [((bx+dx)%sheet.nx)+sheet.nx*((by+dy)%sheet.ny)
                  for dx, dy in [(0,0),(-1,0),(1,0),(0,-1),(0,1)]]
    regions = {"siteB": occ[:, b], "B_and_four_neighbours": occ[:, neighbours].sum(axis=1),
               "whole_x2_column": occ[:, 2::sheet.nx].sum(axis=1)}
    return h_a, delta, e_a, v_a, e_b, v_b, occ, regions


def minimum_kl_for_mean(weights, target):
    """Legendre transform of the calibrated region-count distribution."""
    n = np.arange(len(weights))
    lp = np.log(weights)
    lo, hi = -250., 250.
    for _ in range(72):
        t = (lo+hi)/2
        logz = np.logaddexp.reduce(lp+t*n)
        if np.exp(lp+t*n-logz) @ n < target:
            lo = t
        else:
            hi = t
    t = (lo+hi)/2
    return max(0., float(t*target-np.logaddexp.reduce(lp+t*n)))


def evolve(h_a, delta, start, grids, durations, v_ghz):
    # A symmetric fourth-order commutator-free exponential step; both exponentials
    # include the high-band energies rather than expanding their fast phases.
    alpha = (3-2*math.sqrt(3))/12
    beta = .5-alpha
    output = {}
    index = np.diag_indices(h_a.shape[0])
    nodes = np.array([.5-math.sqrt(3)/6, .5+math.sqrt(3)/6])
    for count in grids:
        states = [start.copy() for _ in durations]
        for n in range(count):
            a, b = (1-np.cos(math.pi*(n+nodes)/count))/2
            for value in (2*(beta*a+alpha*b), 2*(alpha*a+beta*b)):
                h = h_a.copy()
                h[index] += value*delta
                e, v = np.linalg.eigh(h)
                for j, duration in enumerate(durations):
                    dt = math.pi*v_ghz*duration/count
                    states[j] = v @ (np.exp(-1j*e*dt)[:, None]*(v.conj().T @ states[j]))
        assert max(np.max(abs(psi.conj().T@psi-np.eye(start.shape[1]))) for psi in states)<1e-9
        output[count] = states
        print(f"3786 pin-move grid {count} complete", flush=True)
    return output


def run(d):
    old = read(d["source"])
    v_ghz = old["interaction_over_h_GHz"]
    h_a, delta, e_a, v_a, e_b, v_b, occ, regions = make_model(d, old)
    levels = np.count_nonzero(e_a < old["high_band_cost_V"]/2)
    assert levels == 15
    evolved = evolve(h_a, delta, v_a[:, :levels], d["time_meshes"], d["durations_ns"], v_ghz)
    out = {}
    convergence = {}
    for temp in d["temperatures_K"]:
        w = prob_spectrum(e_a, HK*v_ghz*1e9, temp)
        tail = w[levels:].sum()
        assert tail < 1e-34
        p_a = abs(v_a)**2 @ w
        p_b = abs(v_b)**2 @ w
        assert abs(p_a @ occ.sum(axis=1)-2) < 1e-12
        eq_count = {name: counts(p_b, n) for name, n in regions.items()}
        start_mean = {name: float(p_a @ n) for name, n in regions.items()}
        end_mean = {name: float(p_b @ n) for name, n in regions.items()}
        fast_work = float(p_a @ delta)*v_ghz*1e9
        snapshots = {}
        runs = {}
        for mesh, states in evolved.items():
            for duration, psi in zip(d["durations_ns"], states):
                ww = w[:levels]
                p_end = abs(psi)**2 @ ww
                transitions = abs(v_b.conj().T@psi)**2
                work_hz = float(np.sum((e_b[:,None]-e_a[None,:levels])*transitions*ww))*v_ghz*1e9
                rho = (psi*ww) @ psi.conj().T
                rho_b = (v_b*w) @ v_b.conj().T
                distance = float(np.abs(np.linalg.eigvalsh(rho-rho_b)).sum()/2)
                assert work_hz >= -1e-3 and distance <= math.sqrt(max(0., HK*work_hz/(2*temp)))+1e-5
                means = {name: float(p_end @ n) for name, n in regions.items()}
                snapshots.setdefault(str(duration), {})[str(mesh)] = {**means, "work_hz": work_hz}
                budget = HK*(work_hz+d["source_mean_work_halfwidth_over_h_Hz_design"])/temp
                band = {name: tilted_bounds(weights, budget) for name, weights in eq_count.items()}
                for name, x in means.items():
                    assert band[name][0]-1e-8 < x < band[name][1]+1e-8
                runs[str(duration)] = {"final_site_populations_y_rows": (p_end@occ).reshape(3,6).tolist(),
                    "final_region_means": means, "mean_gate_work_over_h_Hz": work_hz,
                    "net_electrons_leaving_region": {k: start_mean[k]-means[k] for k in means},
                    "full_trace_distance_to_B_equilibrium": distance,
                    "new_region_mean_bounds_using_work_plus_registered_error": band}
        out[str(temp)] = {"omitted_initial_probability": float(tail),
            "pin_at_A_populations_y_rows": (p_a @ occ).reshape(3,6).tolist(),
            "pin_at_B_populations_y_rows": (p_b @ occ).reshape(3,6).tolist(),
            "initial_region_means": start_mean, "B_equilibrium_region_means": end_mean,
            "B_equilibrium_region_probabilities": {k: v.tolist() for k, v in eq_count.items()},
            "work_over_h_ceiling_for_sign_from_reference_Hz": {
                k: float(temp/HK)*minimum_kl_for_mean(q, start_mean[k]) for k, q in eq_count.items()},
            "sudden_switch_work_over_h_Hz": fast_work, "finite_ramps": runs}
        convergence[str(temp)] = snapshots
    errors = {"siteB": 0., "B_and_four_neighbours": 0., "whole_x2_column": 0., "work_hz": 0.}
    for vals in convergence.values():
        for vals2 in vals.values():
            a, b = (vals2[str(g)] for g in d["time_meshes"][-2:])
            for k in errors:
                errors[k] = max(errors[k], abs(a[k]-b[k]))
    halfwidth = d["local_density_halfwidth_design_e"]
    shots = {f"outcome_span_{width}": math.ceil(width**2 * math.log(
        2*d["independent_readouts"]/d["sample_family_failure"])/(2*halfwidth**2))
             for width in [1,2]}
    return {"thermal_preparations": out, "grids": convergence, "last_mesh_changes": errors,
            "independent_shots_per_quantity_for_joint_confidence": shots, "is_real_data": False}


def tidy(value):
    if isinstance(value, dict):
        return {k: tidy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [tidy(q) for q in value]
    if isinstance(value, float):
        return float(f"{value:.9g}")
    return value


def close(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(close(u, v) for u, v in zip(a,b))
    return math.isclose(a,b,rel_tol=3e-5,abs_tol=1e-5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    arg = ap.parse_args()
    result = tidy(run(read("inputs.json")))
    if arg.check:
        assert close(result, read("results.json"))
        print("3786 finite charge pin handover and work certificates reproduced")
    else:
        (HERE/"results.json").write_text(json.dumps(result, indent=2)+"\n",encoding="utf8")
