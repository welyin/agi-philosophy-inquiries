"""Rank and absolute sensitivity of leading soft-pole constraints for a photodetachment chain."""
import argparse
import json
import itertools
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPECIES = ["photon", "electron", "proton", "hydrogen", "anion"]


def channel(parent_name, daughter_name, daughter, electron, binding, excess):
    total = daughter + electron + excess
    parent = daughter + electron - binding
    # k and p evaluated in factored form to avoid subtracting squared atomic masses.
    photon = (excess + binding) * (total + parent) / (2 * total)
    relative = math.sqrt(excess * (total + daughter + electron)
                         * (2 * electron + excess) * (2 * daughter + excess)) / (2 * total)
    e_final = math.hypot(electron, relative)
    rows = np.zeros((3, len(SPECIES)))
    i, d = SPECIES.index(parent_name), SPECIES.index(daughter_name)
    rows[0, [0, 1, i, d]] = [-photon, e_final, photon - total, total - e_final]
    rows[1, [0, i]] = [-photon, photon]
    rows[2, [1, d]] = [relative, -relative]
    assert max(abs(rows @ np.ones(len(SPECIES)))) < 3e-7
    return rows, photon, relative, e_final, total


def joint_box_bounds(rows, tolerance):
    # Four free coefficients after fixing the photon. A bounded polytope has vertex maxima.
    matrix = np.asarray(rows)[:, 1:]
    bounds = np.zeros(matrix.shape[1])
    for indices in itertools.combinations(range(len(matrix)), matrix.shape[1]):
        square = matrix[list(indices)]
        scales = np.linalg.norm(square, axis=1)
        if np.any(scales == 0):
            continue
        scaled = square / scales[:, None]
        if np.linalg.matrix_rank(scaled, tol=1e-12) < matrix.shape[1]:
            continue
        for signs in itertools.product((-1, 1), repeat=matrix.shape[1]):
            vertex = np.linalg.solve(scaled, tolerance * np.array(signs) / scales)
            if np.max(abs(matrix @ vertex)) <= tolerance * (1 + 1e-7):
                bounds = np.maximum(bounds, abs(vertex))
    assert np.all(bounds > 0)
    return dict(zip(SPECIES[1:], map(float, bounds)))


def run(cfg):
    h_binding = cfg["centroid_ionization_eV"] + 0.75 * cfg["hyperfine_Hz"] * cfg["planck_eV_s"]
    ea = cfg["affinity_cm_inverse"] * cfg["hc_eV_cm"]
    p_mass, e_mass = cfg["proton_energy_eV_design"], cfg["electron_energy_eV_design"]
    atom = p_mass + e_mass - h_binding
    excess = cfg["excess_CM_kinetic_eV"]
    eps = cfg["Ward_component_budget_eV_design"]
    ranks = {}
    tables = {}
    individual_ranks = {}
    joint_bounds = {}
    for kinetic in [0., excess]:
        rows = []
        for par, daug, mass, b in [("hydrogen", "proton", p_mass, h_binding),
                                    ("anion", "hydrogen", atom, ea)]:
            data, k, p, e_final, total = channel(par, daug, mass, e_mass, b, kinetic)
            rows.extend(data)
            nonzero = data[np.linalg.norm(data[:, 1:], axis=1) > 0, 1:]
            individual_ranks[f"{kinetic}_{par}"] = int(np.linalg.matrix_rank(nonzero / np.linalg.norm(nonzero, axis=1)[:, None]))
            if kinetic == excess:
                tables[par] = {"incoming_photon_eV": k, "outgoing_momentum_eV": p,
                               "electron_daughter_difference_bound": eps / p,
                               "parent_photon_difference_bound": eps / k,
                               "daughter_parent_bound": (2 + e_final / p) * eps / total}
        joint_bounds[str(kinetic)] = joint_box_bounds(rows, eps)
        # Common input scale is physically free. Project onto differences first.
        arr = np.array(rows)
        differences = arr[:, 1:]
        active = differences[np.linalg.norm(differences, axis=1) > 0]
        normalized = active / np.linalg.norm(active, axis=1)[:, None]
        ranks[str(kinetic)] = int(np.linalg.matrix_rank(normalized, tol=1e-12))
    assert ranks[str(excess)] == 4
    affinity_cross = abs(cfg["affinity_cm_inverse"] - cfg["independent_affinity_cm_inverse"]) / math.hypot(
        cfg["affinity_sigma_cm_inverse"], cfg["independent_width_cm_inverse"])
    return {"hydrogen_F0_binding_eV": h_binding, "negative_ion_last_electron_binding_eV": ea,
            "independent_optical_check_in_combined_reported_widths": affinity_cross,
            "negative_ion_total_binding_eV": h_binding + ea,
            "fractional_mass_shift_extra_electron_binding": ea / (atom + e_mass - ea),
            "single_channel_ranks": individual_ranks, "joint_box_bounds_relative_to_photon": joint_bounds,
            "two_channel_ranks_after_fixing_photon_charge": ranks, "budgets": tables}


def verify(new, saved):
    if isinstance(new, dict):
        assert new.keys() == saved.keys()
        for key in new:
            verify(new[key], saved[key])
    elif isinstance(new, list):
        assert len(new) == len(saved)
        for x, y in zip(new, saved):
            verify(x, y)
    elif isinstance(new, float):
        assert math.isclose(new, saved, rel_tol=1e-9, abs_tol=1e-60), (new, saved)
    else:
        assert new == saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        verify(result, json.loads((HERE/"results.json").read_bytes()))
        print(HERE.name, "checks passed")
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
