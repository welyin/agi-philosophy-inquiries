"""Test calibrated step calorimetry on three ports and an exactly indistinguishable split."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = [(0, 1), (0, 2), (1, 2)]


def laplacian(edges):
    matrix = np.zeros((3, 3))
    for (i, j), value in zip(PAIRS, edges, strict=True):
        matrix[i, i] += value
        matrix[j, j] += value
        matrix[i, j] -= value
        matrix[j, i] -= value
    return matrix


def star(links, capacity, frequency):
    return np.diag(links) - np.outer(links, links) / (sum(links) + frequency * capacity)


def invert(delayed):
    # If b_ij=g_i*g_j/G then x_i=sqrt(b_ij*b_ik/b_jk)=g_i/sqrt(G).
    hl, hr, lr = delayed
    x = np.sqrt([hl * hr / lr, hl * lr / hr, hr * lr / hl])
    return x * x.sum()


def numbers(x):
    return np.round(x, 10).tolist()


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    g = np.array(cfg["island_links_pW_per_K"], dtype=float)
    direct = np.array(cfg["direct_links_HL_HR_LR_pW_per_K"])
    capacity, width = cfg["island_capacity_pJ_per_K"], cfg["bin_width_s"]
    step, eps = cfg["step_K"], cfg["independent_deficit_error_pW_per_K"]
    tau = capacity / sum(g)
    delayed = np.array([g[i]*g[j]/sum(g) for i, j in PAIRS])
    plateau = direct + delayed
    assert np.allclose(laplacian(plateau), laplacian(direct) + star(g, capacity, 0))
    ratio = np.exp(-width/tau)
    d0 = delayed * tau/width * (-np.expm1(-width/tau))
    d1, d2 = d0 * ratio, d0 * ratio**2
    measured_ratio = d1 / d0
    fitted_tau = -width / np.log(measured_ratio)
    reconstructed = d0 * (-np.log(measured_ratio)) / (1-measured_ratio)
    fitted_g = invert(reconstructed)
    assert np.allclose(fitted_g, g) and np.allclose(fitted_tau, tau)
    assert np.allclose(plateau-reconstructed, direct) and np.allclose(fitted_tau*sum(fitted_g), capacity)
    assert np.allclose(d1**2/d0, d2)
    d2_box = np.column_stack(((d1-eps)**2/(d0+eps), (d1+eps)**2/(d0-eps)))
    assert np.all(d1 > eps) and np.all((d2_box[:, 0] <= d2) & (d2 <= d2_box[:, 1]))
    frac = cfg["hidden_capacity_fraction_at_first_position"]
    for s in [0, 1j, 7+2j, 250j]:
        split = star(frac*g, frac*capacity, s) + star((1-frac)*g, (1-frac)*capacity, s)
        assert np.allclose(star(g, capacity, s), split)
    island_energy_fJ = 1000 * capacity * step * g[0]/sum(g)
    assert np.isclose(island_energy_fJ, 1000 * tau * step * g[0])
    return {"port_pairs": ["HL", "HR", "LR"], "DC_pW_per_K": numbers(plateau),
            "deficits_by_bin_pW_per_K": numbers(np.vstack((d0, d1, d2))),
            "third_bin_interval_from_first_two": numbers(d2_box),
            "inferred_g_pW_per_K": numbers(fitted_g), "inferred_direct_pW_per_K": numbers(plateau-reconstructed),
            "inferred_capacity_pJ_per_K": numbers(fitted_tau[0]*sum(fitted_g)),
            "inferred_tau_s": numbers(fitted_tau[0]),
            "total_stored_fJ_H_step": numbers(island_energy_fJ),
            "split_stored_fJ_at_two_positions": numbers(island_energy_fJ*np.array([frac, 1-frac]))}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    check = cli.parse_args().check
    data = (json.dumps(calculate(), indent=2) + "\n").encode()
    output = HERE / "results.json"
    if check or output.exists():
        if output.read_bytes() != data:
            raise ValueError("Calorimeter replay differs")
    else:
        with output.open("xb") as fp:
            fp.write(data)
    print("2387", hashlib.sha256(data).hexdigest()[:12])
