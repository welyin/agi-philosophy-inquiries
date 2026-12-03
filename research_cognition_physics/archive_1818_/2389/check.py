"""Infer the local branch from a paid contact and compare a resistive and a storage load."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def port_response(laplacian, capacities, s, load):
    # Rows 0..2 are controlled terminals; row 3 is the addressable interior site.
    interior = laplacian[3:, 3:] + s*np.diag(capacities)
    interior = interior.copy()
    interior[0, 0] += load
    coupling = laplacian[:3, 3:]
    return laplacian[:3, :3] - coupling @ np.linalg.solve(interior, coupling.T)


def build_network(branches, direct):
    matrix = np.zeros((3+len(branches), 3+len(branches)))
    def link(i, j, g):
        matrix[i, i] += g
        matrix[j, j] += g
        matrix[i, j] -= g
        matrix[j, i] -= g
    for (i, j), k in zip(((0, 1), (0, 2), (1, 2)), direct, strict=True):
        link(i, j, k)
    for j, conductances in enumerate(branches, start=3):
        for i, g in enumerate(conductances):
            link(i, j, g)
    return matrix


def rounded(x):
    return np.round(x, 9).tolist()


def calculate():
    cfg = json.loads((HERE/"inputs.json").read_bytes())
    base = json.loads((HERE/cfg["base"]).read_bytes())
    g = np.array(base["island_links_pW_per_K"])
    cap = base["island_capacity_pJ_per_K"]
    fraction = base["hidden_capacity_fraction_at_first_position"]
    k, c = cfg["shunt_pW_per_K"], cfg["added_capacity_pJ_per_K"]
    rows = []
    for a in (fraction, 1-fraction):
        lap = build_network((a*g, (1-a)*g), base["direct_links_HL_HR_LR_pW_per_K"])
        caps = cap*np.array([a, 1-a])
        diff = port_response(lap, caps, 0, k) - port_response(lap, caps, 0, 0)
        total = diff.sum()
        w = diff.sum(axis=1)/total
        resistance = 1/total - 1/k
        assert np.allclose(w, g/g.sum()) and np.isclose(1/(resistance*g.sum()), a)
        assert np.allclose(diff, total*np.outer(w, w))
        comparisons = []
        for s in cfg["laplace_rates_per_s"]:
            fixed = port_response(lap, caps, s, k)
            enlarged = port_response(lap, caps+[c, 0], s, 0)
            delta_sum = (enlarged-fixed).sum()
            assert np.isclose(delta_sum, 0) if s*c == k else np.sign(delta_sum)==np.sign(s*c-k)
            comparisons.append(float(delta_sum))
        rows.append({"physical_shunted_share": a, "DC_summed_increment_pW_per_K": rounded(total),
                     "recovered_thermal_resistance_K_per_pW": rounded(resistance),
                     "harmonic_temperature_weights": rounded(w),
                     "unloaded_energy_at_site_fJ": rounded(1000*caps[0]*w[0]*base["step_K"]),
                     "storage_minus_bath_summed_admittance_at_10_25_50": rounded(comparisons)})
    # The same rank-one identity on a non-star internal network with a real inter-island edge.
    lap = build_network(([1, 3, 5], [2, 4, 1]), [0.1, 0.3, 0.2])
    lap[3:, 3:] += np.array([[2, -2], [-2, 2]])
    caps = np.array([.2, .3])
    for s in [0, 3, 25]:
        kernel = np.linalg.inv(lap[3:, 3:] + s*np.diag(caps))
        w = -lap[:3, 3:]@kernel[:, 0]
        diff = port_response(lap, caps, s, k) - port_response(lap, caps, s, 0)
        assert np.allclose(diff, np.outer(w,w)*k/(1+k*kernel[0, 0]))
        if not s:
            assert np.isclose(w.sum(), 1)
    bound = cfg["normalized_tail_power_bound_pW_per_K"]
    T = cfg["finite_window_s"]
    s = k/c
    return {"two_placements": rows, "crossover_s_inverse": s,
            "tail_uncertainty_single_trace_pW_per_K": rounded(bound*np.exp(-s*T)),
            "independent_trace_difference_tail_bound_pW_per_K": rounded(2*bound*np.exp(-s*T)),
            "interacting_nonstar_network_checked": True}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    check = cli.parse_args().check
    raw = (json.dumps(calculate(), indent=2) + "\n").encode()
    path = HERE/"results.json"
    if check or path.exists():
        if path.read_bytes() != raw:
            raise ValueError("Local thermal contact replay differs")
    else:
        with path.open("xb") as fp:
            fp.write(raw)
    print("2389", hashlib.sha256(raw).hexdigest()[:12])
