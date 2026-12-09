"""Continuum band pumping and held-out transport with published CSV rows."""
import argparse
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def matrix(short, long, q, phase, cutoff):
    n = np.arange(-cutoff, cutoff + 1)
    energy = 4 * (n + q)**2 + (4 * short + long) / 2
    h = np.diag(energy).astype(complex)
    i = np.arange(len(n) - 1)
    h[i + 1, i] = -long / 4 * np.exp(-1j * phase)
    h[i, i + 1] = h[i + 1, i].conj()
    i = i[:-1]
    h[i + 2, i] = h[i, i + 2] = short
    return h


def pump(short, long, cutoff, grid, orientation=1):
    # Axes: q, phase, Fourier mode, band.
    states = np.empty((grid, grid, 2 * cutoff + 1, 2), complex)
    min_gaps = np.full(2, np.inf)
    for k in range(grid):
        for j in range(grid):
            h = matrix(short, long, k / grid - 0.5,
                       orientation * 2 * np.pi * j / grid, cutoff)
            e, v = np.linalg.eigh(h)
            min_gaps = np.minimum(min_gaps, np.diff(e[:3]))
            states[k, j] = v[:, :2]
    along_q = np.roll(states, -1, axis=0)
    # u_{q+1}(n) = u_q(n+1). The dropped coefficient is outside the basis.
    along_q[-1, :, :-1, :] = states[0, :, 1:, :]
    along_q[-1, :, -1, :] = 0
    link_q = (states.conj() * along_q).sum(axis=2)
    link_p = (states.conj() * np.roll(states, -1, axis=1)).sum(axis=2)
    plaquette = (link_q * np.roll(link_p, -1, axis=0)
                 * np.roll(link_q, -1, axis=1).conj() * link_p.conj())
    flux = np.angle(plaquette)
    return {"chern": (flux.sum(axis=(0, 1)) / (2 * np.pi)).tolist(),
            "minimum_gaps_Erl_on_mesh": min_gaps.tolist(),
            "min_overlap": float(min(abs(link_q).min(), abs(link_p).min())),
            "max_abs_plaquette_phase": float(abs(flux).max())}


def material_tests(d):
    rub = d["rubidium"]
    differences = []
    for (p, s), (v, e) in zip(rub["site_map_halfstep"], rub["com_halfstep"]):
        differences.append({"site_minus_com": p-v, "max_possible_sd": s+e,
                            "sd_if_uncorrelated": float(np.hypot(s, e))})
    # Exact iteration of the reported two-band transfer model; no new Rb observations.
    p1, p2 = [x[0] for x in rub["site_map_halfstep"]]
    trans = np.array([[p1, 1-p2], [1-p1, p2]])
    occ = np.eye(2)
    pos = np.zeros(2)
    positions = []
    for _ in range(4):
        occ = trans @ occ
        pos += (occ[0] - occ[1]) / 2
        positions.append(pos.tolist())
    pot = d["potassium"]
    com = {(u, int(i)): (x, e) for u, i, x, e in pot["csv"]["1d"]["rows"]}
    frac, frac_err = pot["prepared_atom_fraction_in_doubly_occupied_cells_repulsive"]
    trials = []
    for m in range(1, 6):
        x, sx = com[0., m]
        rep, sr = com[3.1, m]
        att, sa = com[-3.1, m]
        pred = (1-frac) * x
        # Interval propagation (product, differential) with no covariance input.
        pred_box = [(1-frac-frac_err)*(x-sx), (1-frac+frac_err)*(x+sx)]
        trials.append({"cycle": m, "baseline": x, "attractive": att, "repulsive": rep,
                       "repulsive_pred": pred, "residual": rep-pred,
                       "pred_one_reported_width_input_box": pred_box,
                       "obs_one_reported_width_input_box": [rep-sr, rep+sr],
                       "rep_minus_baseline": rep-x, "rep_minus_baseline_box_radius": sr+sx,
                       "attractive_minus_baseline": att-x,
                       "attractive_minus_baseline_box_radius": sa+sx})
    do_rows = pot["csv"]["2b"]["rows"]
    pair = {(u, t): (x, s) for u, t, x, s in do_rows}
    paired_splits = []
    for t in sorted(t for u, t in pair if u == 0 and isinstance(t, float)):
        a, sa = pair[-3., t]
        b, sb = pair[0., t]
        paired_splits.append({"time": t, "attractive_minus_free": a-b,
                              "sum_of_SEM": sa+sb})
    late = trials[-1]
    return {"rubidium_efficiency_channel_checks": differences,
            "rubidium_predicted_markov_positions_dl": positions,
            "yb_shifts_minus_integer": [d["ytterbium"][key][0]-1 for key in
                                        ("cRM_shift_per_cycle", "sliding_shift_per_cycle")],
            "potassium_held_out": trials, "potassium_pair_readout": paired_splits,
            "potassium_fifth_cycle_repulsive_to_free": late["repulsive"]/late["baseline"],
            "minimum_pair_split_minus_one_sum_of_SEM":
                min(t["attractive_minus_free"]-t["sum_of_SEM"] for t in paired_splits)}


def calculate(d):
    results = material_tests(d)
    params = d["mesh"]
    continuum = {}
    for label in ("coarse", "fine"):
        cutoff, grid = params[label]
        tests = {}
        for short in params["vs_samples_Ers"]:
            tests[str(short)] = pump(short, params["vl_Erl"], cutoff, grid)
        tests["reverse_10"] = pump(10., params["vl_Erl"], cutoff, grid, -1)
        tests["sliding"] = pump(0., params["vl_Erl"], cutoff, grid)
        continuum[label] = tests
    results["continuum"] = continuum
    roots = []
    for long in (params["vl_Erl"], params["deep_extra_vl_Erl"]):
        short = long**2/64
        e = np.linalg.eigvalsh(matrix(short, long, 0., np.pi/2, 14))
        roots.append({"vl": long, "vs_critical": short, "periodic_gap_23_Erl": e[2]-e[1],
                      "periodic_gap_12_Erl": e[1]-e[0]})
    results["exact_crossings"] = roots
    for mesh in continuum.values():
        for name, chern in [("4.0", [1,1]), ("10.0", [1,-1]),
                            ("reverse_10", [-1,1]), ("sliding", [1,1])]:
            assert np.allclose(mesh[name]["chern"], chern, atol=1e-10)
    assert max(abs(t["periodic_gap_23_Erl"]) for t in roots) < 2e-10
    assert len(results["potassium_pair_readout"]) == 9
    return results


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 9) or 0.
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((BASE/"inputs.json").read_text(encoding="utf8"))
    result = rounded(calculate(data))
    path = BASE/"results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf8")) == result
        print("3380 continuum, experimental holdouts and stored results match")
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
