"""Offline check of diamond flux selection, neutron diffraction, and measured time scales."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def directions():
    raw = np.asarray(P["local_axes_unnormalized"], dtype=float)
    h = np.asarray(P["field_direction"], dtype=float)
    return raw / math.sqrt(3), (1 - raw) / 8, h / np.linalg.norm(h)


def projected_intensity(hkl, axes, sites, moments):
    g = np.asarray(hkl)
    phases = np.exp(2j * math.pi * (sites @ g))
    field = np.einsum("s,s,si->i", phases, moments, axes)
    field -= g * np.dot(g, field) / np.dot(g, g)
    return float(np.vdot(field, field).real)


def diffraction():
    axes, sites, h = directions()
    q_values = [(0, 0, 2), (2, 2, 0), (2, 0, 0), (2, 0, 2), (2, -2, 0)]
    unit = projected_intensity(q_values[0], axes, sites, axes @ h)
    result = {}
    for extra in [0.0, 0.2, -0.2]:
        moments = axes @ h + extra
        net = moments @ axes
        np.testing.assert_allclose(net, 4 * h / 3, atol=1e-14)
        vals = [projected_intensity(g, axes, sites, moments) / unit for g in q_values]
        np.testing.assert_allclose(vals[1] - vals[4], 1, atol=1e-14)
        result[str(extra)] = {str(g): v for g, v in zip(q_values, vals)}
    np.testing.assert_allclose(list(result["0.0"].values()), [1, 1, 0.5, 0.25, 0], atol=1e-14)
    return result


def flux():
    axes, _, h = directions()
    closed = []
    for i, j, k in itertools.permutations(range(4), 3):
        oriented_loop = [axes[i], -axes[j], axes[k], -axes[i], axes[j], -axes[k]]
        closed.append(np.linalg.norm(np.sum(oriented_loop, axis=0)))
    assert max(closed) < 1e-14
    mu = P["magnetic_moment_muB"] * 9.2740100657e-24
    b = P["field_pulse_Oe"] * 1e-4
    field_projection = axes @ h
    return {"closed_hexagon_orientations_checked": len(closed),
            "largest_endpoint_residual_bond_units": max(closed),
            "charge_A_m": 2 * mu / (P["diamond_bond_angstrom"] * 1e-10),
            "single_flip_abs_Zeeman_over_kB_K": (2 * mu * b * abs(field_projection) / 1.380649e-23).tolist()}


def measured_times():
    p, cold = P["pulse_T_K"], P["cold_T_K"]
    result = {}
    for mode in ["low", "high"]:
        fit = P["Arrhenius_" + mode + "_AC"]
        tau0, delta = fit["tau0_s"], fit["Delta_K"]
        spread, width = fit["width_tau0_s"], fit["width_Delta_K"]
        time = tau0 * math.exp(delta / p)
        result[mode] = {"at_pulse_T_s": time, "measured_pulse_to_AC_tau": P["pulse_tau_s"] / time,
                        "nominal_box_at_pulse_T_s": [(tau0 + sign * spread) * math.exp((delta + sign * width) / p) for sign in [-1, 1]]}
        if mode == "low":
            result[mode]["at_cold_T_extrapolated_s"] = tau0 * math.exp(delta / cold)
    result["anchored_test_s"] = {
        label: P["pulse_tau_s"] * math.exp(energy * (1 / cold - 1 / p))
        for label, energy in [("formation_only", P["estimated_free_charge_energy_K"]),
                              ("low_AC_effective_barrier", P["Arrhenius_low_AC"]["Delta_K"])]}
    return result


def rounded(item):
    if isinstance(item, dict):
        return {key: rounded(value) for key, value in item.items()}
    if isinstance(item, list):
        return [rounded(value) for value in item]
    if isinstance(item, (float, np.floating)):
        return float(f"{item:.11g}") if abs(item) > 1e-27 else 0.0
    return item


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded({"flux": flux(), "directional_intensity": diffraction(), "times": measured_times()})
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("3235: OK")
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
