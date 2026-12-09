"""Compare actual site pressure in a positive transfer and in a physical generator."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def diag_function(h, f):
    e, v = np.linalg.eigh(h)
    return (v * f(e)) @ v.conj().T


def divided_log(a, da):
    z, v = np.linalg.eigh(a)
    dz = z[:, None] - z
    l = np.empty_like(dz)
    np.divide(np.log(z[:, None] / z), dz, out=l, where=abs(dz) > 1e-10)
    np.fill_diagonal(l, 1 / z)
    return v @ (l * (v.conj().T @ da @ v)) @ v.conj().T


def apparatus(p, spin, u=0., field=0.):
    sites = np.array(p["sites_ccw"])
    a = p["onsite"] * np.eye(4, dtype=complex)
    da, db = np.zeros_like(a), np.zeros_like(a)
    for j in range(4):
        k = (j + 1) % 4
        dx, dy = sites[k] - sites[j]
        slope = 2 * np.sign(dx * dy)
        area = (sites[j, 0] * sites[k, 1] - sites[j, 1] * sites[k, 0]) / 2
        phase = spin * p["internal_flux_spin_up"] / 4 + field * area
        a[k, j] = -p["hop"] * np.exp(u * slope + 1j * phase)
        a[j, k] = a[k, j].conj()
        da[k, j], db[k, j] = slope * a[k, j], 1j * area * a[k, j]
        da[j, k], db[j, k] = da[k, j].conj(), db[k, j].conj()
    return a, da, db


def average_operator(energies, v, op, begin, width):
    gap = energies[:, None] - energies
    filter_ = np.sinc(gap * width / (2 * np.pi)) * np.exp(1j * gap * (begin + width / 2))
    return v @ ((v.conj().T @ op @ v) * filter_) @ v.conj().T


def evaluate(p):
    sites = np.array(p["sites_ccw"])
    quad = np.diag(sites[:, 0] ** 2 - sites[:, 1] ** 2)
    local = np.zeros((4, 4))
    local[p["loaded_site"], p["loaded_site"]] = 1
    load, eps = p["shear_load_transfer_units"], p["calibration_strain_step"]
    area, tau, width = p["quadrupole_area"], p["pulse_length"], p["meter_width"]
    rows = []
    for spin in (1, -1):
        a, da, db = apparatus(p, spin)
        z, v = np.linalg.eigh(a)
        initial, energies = v[:, 0], np.log(z)
        frequency = energies - energies[0]
        weight = np.ones(4)
        weight[1:] = np.expm1(frequency[1:]) / frequency[1:]
        h = diag_function(a, np.log)
        direct = -(initial.conj() @ db @ initial).real / z[0]
        qrn = v.conj().T @ (quad @ initial)
        load_h = load / z[0]
        for kind in ["original", "transfer_site", "physical_energy_site"]:
            load_a = load if kind == "transfer_site" else 0.
            lam = load_h if kind == "physical_energy_site" else 0.
            hu = divided_log(a, da + load_a * local) + lam * local

            def actual(u, b):
                mat = apparatus(p, spin, u, b)[0] + load_a * u * local
                return diag_function(mat, np.log) + lam * u * local

            fd = (actual(eps, 0.) - actual(-eps, 0.)) / (2 * eps)
            assert np.linalg.norm(hu - fd) < 1e-7
            mu_fd = -(np.linalg.eigvalsh(actual(0., eps))[0] -
                      np.linalg.eigvalsh(actual(0., -eps))[0]) / (2 * eps)
            mixed = np.imag(qrn.conj() * (v.conj().T @ hu @ initial)) / 4
            displacements = []
            work = []
            kicked = []
            for s in (1, -1):
                after = diag_function(h + s * area / tau * quad,
                                      lambda e: np.exp(-1j * tau * e)) @ initial
                displacements.append(after)
                work.append(float((after.conj() @ h @ after).real - energies[0]))
                kicked.append(diag_function(quad, lambda q: np.exp(-1j * s * area * q)) @ initial)
            meter = []
            for t in p["delays"]:
                observable = average_operator(energies, v, -hu, t, width)
                expectations = [(psi.conj() @ observable @ psi).real for psi in displacements]
                meter.append(float((expectations[0] - expectations[1]) / (16 * area)))
            raw = [(s.conj() @ (-hu) @ s).real for s in kicked]
            rows.append({
                "spin": spin, "device": kind, "rest_energy": energies[0],
                "line_frequencies": frequency.tolist(), "eigenvalues_of_A": z.tolist(),
                "matched_onsite_energy_coefficient": load_h if kind != "original" else 0.,
                "ground_shear_force": float(-(initial.conj() @ hu @ initial).real),
                "direct_moment": float(direct), "field_fd_moment": float(mu_fd),
                "unweighted_weak_kick": float(sum(mixed)), "full_weighted_read": float(weight @ mixed),
                "per_line_weighted": (weight * mixed).tolist(),
                "instant_finite_kick_over_16area": float((raw[0] - raw[1]) / (16 * area)),
                "finite_pulse_meter_over_16area": meter, "cyclic_source_work": work,
                "positive_floor_for_matrix_inside_log_abs_u_leq_.03": p["onsite"] -
                    2 * p["hop"] * np.exp(2 * .03) - abs(load_a) * .03
            })
        base, a_load, h_load = rows[-3:]
        slope = (h_load["full_weighted_read"] - base["full_weighted_read"]) / load
        cancel = -direct / slope
        h_load["transfer_units_load_to_cancel_weighted_read"] = float(cancel)
        h_load["real_onsite_load_to_cancel_weighted_read"] = float(cancel / z[0])
        h_load["slope_from_two_lines"] = float(spin * (weight[2] - weight[1]) / (16 * z[0]))
        assert abs(slope - h_load["slope_from_two_lines"]) < 2e-14
        assert abs(a_load["per_line_weighted"][1] + spin * load / (16 * z[0])) < 1e-12
    return rows


def close(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(close(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(close(a, b) for a, b in zip(x, y))
    if isinstance(x, (float, np.floating)):
        return bool(np.isclose(x, y, atol=3e-8, rtol=1e-7))
    return x == y


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    config = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
    result = evaluate(config)
    for base, a_load, h_load in (result[:3], result[3:]):
        assert abs(base["direct_moment"] - base["field_fd_moment"]) < 1e-8
        assert abs(base["direct_moment"] - a_load["full_weighted_read"]) < 1e-12
        assert abs(base["direct_moment"] - h_load["full_weighted_read"]) > .001
        assert abs(a_load["ground_shear_force"] - h_load["ground_shear_force"]) < 1e-10
        assert abs(base["instant_finite_kick_over_16area"] -
                   h_load["instant_finite_kick_over_16area"]) < 1e-10
    path = HERE / "independent_results.json"
    if args.check:
        assert close(result, json.loads(path.read_text(encoding="utf-8")))
        print("3520 independent positive apparatus and finite signed pressure verified")
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
