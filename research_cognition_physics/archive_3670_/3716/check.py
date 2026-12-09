"""Parity-selected 133Cs lattice spectrum and independent shallow-dimer transfer."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent


def lattice_response(cfg, depth, cutoff=10):
    mass = cfg["mass_u"] * cfg["u_kg"]
    depth_period = cfg["lattice_period_nm"] * 1e-9
    recoil = cfg["h_J_s"] / (8 * mass * depth_period**2)
    order = np.arange(-cutoff, cutoff + 1)
    hopping = np.diag(np.full(len(order) - 1, -depth / 4), 1)
    energy, coeff = np.linalg.eigh(np.diag(4 * recoil * order**2) + hopping + hopping.T)
    # Cell-average normalisation. The shared transverse and volume factors cancel.
    angle = 2 * np.pi * np.arange(512) / 512
    phi = np.exp(1j * np.outer(angle, order)) @ coeff[:, :3]
    phi *= np.exp(-1j * np.angle(phi[np.argmax(abs(phi), axis=0), np.arange(3)]))
    np.testing.assert_allclose(phi.imag, 0, atol=1e-12)
    g, p, d = phi.real.T
    np.testing.assert_allclose(np.mean(phi.real**2, axis=0), 1, atol=1e-13)
    odd_overlap = np.mean(p * g**3)
    pair_overlap = np.mean(p**2 * g**2)
    single_overlap = np.mean(d * g**3)
    fake_single = np.mean(d * g * np.cos(angle))
    fake_odd = np.mean(p * g * np.cos(angle))
    broken_odd = np.mean(p * g * np.sin(angle))
    np.testing.assert_allclose([odd_overlap, fake_odd], 0, atol=1e-12)
    assert abs(fake_single) > 0.01 and abs(broken_odd) > 0.01 and pair_overlap > 0
    gaps = energy[1:3] - energy[0]
    return {
        "recoil_Hz": recoil,
        "gap_odd_Hz": gaps[0],
        "gap_even_Hz": gaps[1],
        "pair_both_odd_Hz": 2 * gaps[0],
        "overlap_both_odd": pair_overlap,
        "absolute_overlap_single_even": abs(single_overlap),
        "two_boson_pair_to_even_exclusive_strength": pair_overlap**2 / (2 * single_overlap**2),
        "abs_one_body_cos_even_overlap": abs(fake_single),
        "abs_one_body_sin_odd_overlap": abs(broken_odd),
    }


def shallow_roots(cfg, field, model):
    # Equation 13 in dimensionless inverse-length units; energy/h is in MHz.
    mass = cfg["mass_u"] * cfg["u_kg"]
    h = cfg["h_J_s"]
    mean = model["mean_in_bohr"]
    scale = mean * cfg["bohr_m"] * 2 * np.pi * np.sqrt(mass * 1e6 / h)
    offset = mean / (model["background_in_bohr"] - mean)
    gamma = np.array(model["coupling_over_h_MHz"])
    mu = np.array(model["relative_moments_in_muB"])
    bare = mu * cfg["bohr_magneton_Hz_per_G"] * 1e-6 * (field - np.array(model["crossing_G"]))
    upper = model["max_binding_energy_over_h_MHz"]
    poles = sorted(-x for x in bare if 0 < -x < upper)
    edges = [0.0, *poles, upper]

    def residual(x):
        return scale * np.sqrt(x) - offset - np.sum(gamma / (2 * (x + bare)))

    roots = []
    for interval, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        low += 1e-10 if interval or np.any(bare == 0) else 0
        high -= 1e-10 if interval < len(edges) - 2 else 0
        if residual(low) * residual(high) > 0:
            continue
        for _ in range(65):
            mid = (low + high) / 2
            if residual(mid) > 0:
                high = mid
            else:
                low = mid
        root = (low + high) / 2
        assert abs(residual(root)) < 1e-10
        roots.append(root * 1000)
    return roots


def evaluate(cfg):
    depth = cfg["depth_over_h_Hz"]
    nominal = lattice_response(cfg, depth)
    converged = lattice_response(cfg, depth, 16)
    np.testing.assert_allclose(list(nominal.values()), list(converged.values()), rtol=1e-10)
    sensitivity = cfg["depth_sensitivity_fraction"]
    variants = [lattice_response(cfg, depth * (1 + sign * sensitivity)) for sign in [-1, 1]]
    field = cfg["B_effective_G"]
    model = cfg["three_channel_model"]
    fieldwidth = cfg["B_Chicago_systematic_G"] + cfg["B_2009_systematic_G"]
    central = shallow_roots(cfg, field, model)
    assert len(central) == 1
    one_at_a_time = {}
    for value, width in [
        ("coupling_over_h_MHz", "reported_coupling_width_MHz"),
        ("relative_moments_in_muB", "reported_moment_width_in_muB"),
        ("crossing_G", "reported_crossing_width_G"),
    ]:
        for i, (nom, half) in enumerate(zip(model[value], model[width])):
            if half == 0:
                continue
            pair = []
            for sign in [-1, 1]:
                varied = copy.deepcopy(model)
                varied[value][i] = nom + sign * half
                pair.append(max(shallow_roots(cfg, field, varied)))
            one_at_a_time[f"{value}_channel_{i+1}"] = pair
    combined = copy.deepcopy(model)
    combined["coupling_over_h_MHz"][1] -= combined["reported_coupling_width_MHz"][1]
    # Illustrative sensitivity after the point comparison, not a recalibration.
    jointly_shifted = max(shallow_roots(cfg, field + fieldwidth, combined))
    # Published held-out experimental values enter only after model evaluation.
    return {
        "lattice": nominal,
        "gap_even_Hz_at_minus_plus_1percent_depth": [v["gap_even_Hz"] for v in variants],
        "heldout_Chicago_lattice_center_Hz_and_reported_width": [8180, 20],
        "center_minus_lattice_prediction_Hz": 8180 - nominal["gap_even_Hz"],
        "nominal_vertical_harmonic_even_Hz": 2 * cfg["vertical_trap_Hz"],
        "observed_vertical_center_Hz_and_reported_width": [890, 10],
        "dimer": {
            "predicted_all_positive_shallow_roots_kHz": central,
            "heldout_Chicago_bound_center_kHz_and_reported_width": [197, 1],
            "observed_minus_model_kHz": 197 - central[0],
            "root_kHz_field_shift_minus_plus_15mG": [
                max(shallow_roots(cfg, field + sign * fieldwidth, model)) for sign in [-1, 1]
            ],
            "root_kHz_each_parameter_minus_plus_one_published_width": one_at_a_time,
            "illustrative_root_kHz_plus_15mG_and_lower_d_width": jointly_shifted,
        },
    }


def check_nested(got, reference):
    if isinstance(got, dict):
        assert got.keys() == reference.keys()
        for key, item in got.items():
            check_nested(item, reference[key])
    else:
        np.testing.assert_allclose(got, reference, rtol=1e-9, atol=1e-9)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = evaluate(json.loads((BASE / "inputs.json").read_text(encoding="utf-8")))
    target = BASE / "results.json"
    if args.check:
        check_nested(result, json.loads(target.read_text(encoding="utf-8")))
        print("PASS: even band, exclusive odd pair, and transferred shallow dimer")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
