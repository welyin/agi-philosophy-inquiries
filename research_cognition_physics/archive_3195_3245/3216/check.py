"""Molecular COM recoil, two Bloch modes and finite-resolution constituent tests."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def cell_modes(depth, cutoff):
    momenta = np.arange(-cutoff, cutoff + 1)
    diagonal = 4 * momenta**2 + depth / 2
    hopping = np.full(len(momenta) - 1, -depth / 4)
    energy, states = np.linalg.eigh(np.diag(diagonal) + np.diag(hopping, 1) + np.diag(hopping, -1))
    x = np.arange(512) / 512
    basis = np.exp(2j * np.pi * np.outer(x, momenta))
    modes = basis @ states[:, [0, 2]]
    density = np.abs(modes)**2
    assert np.allclose(np.mean(density, axis=0), 1)
    return np.array([energy[2] - energy[0], *np.mean(density**2, axis=0)])


def form_factor(momentum_over_kappa):
    x = momentum_over_kappa / 4
    return math.atan(x) / x if x != 0 else 1.0


def constituent_scan(q, kappa):
    ratio = q / kappa
    elastic = form_factor(ratio)**2
    even_strength = (1 + form_factor(2 * ratio)) / 2
    # Independent quadrature of the radial exponential density and angular average.
    nodes, weights = np.polynomial.legendre.leggauss(72)
    y = (nodes + 1) * 20
    radial_weights = weights * 20 * np.exp(-y)
    direct = radial_weights @ np.sinc(ratio * y / (4 * math.pi))
    assert abs(direct**2 - elastic) < 1e-11
    assert elastic <= even_strength <= 1.0
    return {
        "q_over_kappa": ratio,
        "same_elastic_weight": elastic,
        "symmetric_fraction_outside_bound_line": 1 - elastic / even_strength,
        "one_constituent_fraction_outside_bound_line": 1 - elastic,
    }


def calculate():
    geo, ramsey = P["geometry"], P["ramsey"]
    h = P["h_J_s"]
    hbar = h / (2 * math.pi)
    atom = P["li6_mass_u"] * P["atomic_mass_unit_kg"]
    molecule = 2 * atom
    wavelength = geo["lambda_nm"] * 1e-9
    d = wavelength / (2 * math.sin(math.radians(geo["crossing_deg"]) / 2))
    q = 2 * math.pi / d
    omega = 2 * math.pi * geo["axial_trap_Hz"]
    first_freq = h / (2 * molecule * d**2)
    velocity = h / (molecule * d)
    bands = cell_modes(ramsey["depth_in_recoils"], 14)
    assert np.allclose(bands, cell_modes(ramsey["depth_in_recoils"], 20), rtol=1e-11)
    gap, local_s, local_d = bands
    assert local_s > local_d
    bare = gap * geo["published_recoil_Hz_rounded"]
    correction = (2 / 7) * ramsey["input_chemical_potential_Hz"] * (local_s - local_d)
    measured = ramsey["reported_fitted_Hz"]
    scans = []
    for binding in P["finite_size_test"]["binding_kHz"]:
        kappa = math.sqrt(atom * h * binding * 1e3) / hbar
        scans.append({
            "binding_kHz": binding,
            "inverse_kappa_nm": 1e9 / kappa,
            "experiment_momentum": constituent_scan(q, kappa),
            "proposed_counterpropagating_momentum": constituent_scan(4 * math.pi / wavelength, kappa),
        })
    return {
        "geometry_spacing_um": d * 1e6,
        "geometry_recoil_Hz": first_freq / 4,
        "guided_frequencies_Hz": [first_freq, 4 * first_freq],
        "unbound_single_atom_with_same_impulse_Hz": 2 * first_freq,
        "arm_velocity_mm_s": 1e3 * velocity,
        "maximum_separation_um": 2e6 * velocity / omega,
        "separation_minus_report_um": (2e6 * velocity / omega
                                       - P["guided_motion"]["reported_max_arm_separation_um_approx"]),
        "return_ms": 1000 * math.pi / omega,
        "ramsey": {
            "gap_in_recoil_units": gap,
            "dimensionless_cell_inverse_participations_s_d": [local_s, local_d],
            "computed_bare_Hz_from_rounded_recoil": bare,
            "computed_mean_field_differential_Hz": correction,
            "computed_TF_Hz": bare - correction,
            "bare_minus_measurement_Hz": bare - measured,
            "TF_minus_measurement_Hz": bare - correction - measured,
            "author_calculations_minus_measurement_Hz": [
                ramsey["published_one_particle_calc_Hz"] - measured,
                ramsey["published_mean_field_calc_Hz"] - measured,
            ],
        },
        "two_constituent_design": scans,
    }


def rounded(data):
    if isinstance(data, dict):
        return {key: rounded(value) for key, value in data.items()}
    if isinstance(data, list):
        return [rounded(value) for value in data]
    if isinstance(data, (float, np.floating)):
        return round(float(data), 11)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = rounded(calculate())
    saved = HERE / "results.json"
    if args.check:
        if json.loads(saved.read_text(encoding="utf-8")) != results:
            raise SystemExit("3216 mismatch")
        print("PASS 3216")
    else:
        saved.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
