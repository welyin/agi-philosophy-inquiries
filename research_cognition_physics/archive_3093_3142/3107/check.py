"""Infer the finite-frequency spectral budget of a complete local energy from two energy moments."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def terms(data, improvement):
    size = data["sites"]
    basis = np.arange(2**size)
    onsite_z = [1 - 2 * ((basis >> i) & 1) for i in range(size)]
    assigned = []
    for i, z in enumerate(onsite_z):
        j = (i + 1) % size
        other = onsite_z[j]
        h = np.diag((data["longitudinal"] + (-1)**i * data["staggered_z"]) * z
                    + data["zz"] * z * other + improvement * (other - z))
        h[basis ^ (1 << i), basis] = data["transverse"] + data["period_four_x"] * (i % 4)
        swap = z != other
        h[basis[swap] ^ (1 << i) ^ (1 << j), basis[swap]] = data["hopping"]
        assigned.append(h)
    return assigned


def run(data):
    size = data["sites"]
    original = terms(data, 0.0)
    H = sum(original)
    energy, vectors = np.linalg.eigh(H)
    p = np.exp(-data["beta"] * (energy - min(energy)))
    p /= sum(p)
    rho = (vectors * p) @ vectors.T
    gaps = energy[:, None] - energy[None, :]
    prob = p[None, :] - p[:, None]
    positive = gaps > 1e-11
    result = []
    for improvement in (0.0, data["local_energy_improvement"]):
        local = terms(data, improvement)
        assert np.allclose(sum(local), H)
        matrix = np.array([vectors.T @ h @ vectors for h in local])
        # D_yx from cyclicity: Tr([rho,h_y][H,h_x]); multiply with the reverse indices.
        rho_comm = np.array([rho @ h - h @ rho for h in local])
        h_comm = np.array([H @ h - h @ H for h in local])
        double = np.einsum('aij,bji->ab', rho_comm, h_comm)
        assert np.max(np.abs(double - double.T)) < 1e-11
        assert np.max(np.abs(double.sum(axis=1))) < 1e-11
        offsets = np.arange(size)
        periodic_distance = np.minimum((offsets[:, None]-offsets) % size,
                                       (offsets-offsets[:, None]) % size)
        assert np.max(np.abs(double[periodic_distance > 2])) < 1e-11
        def spectral(index):
            q = 2 * np.pi * index / size
            phases = np.exp(-1j * q * offsets)
            op = np.einsum('a,aij->ij', phases, matrix)
            weights = prob * (np.abs(op)**2 + np.abs(op.T)**2) / (2 * size)
            first = float(np.sum(weights[positive] * gaps[positive]))
            static = float(2 * np.sum(weights[positive] / gaps[positive]))
            fast = positive & (gaps >= data["candidate_speed"] * q)
            fast_static = float(2 * np.sum(weights[fast] / gaps[fast]))
            local_moment = float((phases.conjugate() @ double @ phases).real / (2 * size))
            assert math.isclose(first, local_moment, rel_tol=1e-9, abs_tol=1e-11)
            return first, static, fast_static

        first_pi = spectral(size // 2)[0]
        first_half = spectral(size // 4)[0]
        a = first_pi / 2
        b = (first_half - a) / 2
        q = 2 * math.pi / size
        w_half = (1 - math.cos(2 * q)) / 2
        w_pi = ((1 - math.cos(q)) - w_half) / 2
        pred = w_pi * first_pi + w_half * first_half
        err = (abs(w_pi) + abs(w_half)) * data["first_moment_calibration_error"]
        first, static, fast = spectral(1)
        assert math.isclose(pred, first, rel_tol=1e-9)
        velocity = data["candidate_speed"]
        fast_limit = 2 * (pred + err) / (velocity*q)**2
        assert fast <= fast_limit
        result.append({
            "density_improvement": improvement, "first_pi": first_pi, "first_pi_over_two": first_half,
            "coefficient_a": a, "coefficient_b": b, "heldout_q": q,
            "predicted_first": pred, "direct_first": first, "calibration_box_half_width": err,
            "fast_susceptibility_upper_with_errors": fast_limit,
            "direct_fast_susceptibility": fast, "direct_total_dynamic_susceptibility": static,
            "maximum_residue_in_fast_sector_at_heldout_q": fast_limit * q*q,
        })
    return {"dimension": len(energy), "local_terms": size, "separate_calibrations": result}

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
