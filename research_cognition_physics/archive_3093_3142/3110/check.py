"""Exact finite coherent orientation sum, reduced to matrices on the physical two-form labels."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def area_rotation(axes, pairs, left):
    rotation = np.eye(axes, dtype=int)
    rotation[left:left+2, left:left+2] = [[0, -1], [1, 0]]
    area = np.array([[rotation[a, i] * rotation[b, j] - rotation[a, j] * rotation[b, i]
                      for i, j in pairs] for a, b in pairs])
    assert np.array_equal(area.T @ area, np.eye(len(pairs)))
    return area


def run(data):
    axes = data["axes"]
    pairs = list(itertools.combinations(range(axes), 2))
    count = len(pairs)
    I = np.eye(count)
    initial = I.reshape(-1) / math.sqrt(count)
    lap = np.zeros((count**2, count**2))
    for j, rate in enumerate(data["quarter_turn_rates"]):
        area = area_rotation(axes, pairs, j)
        transport = np.kron(area, area)
        lap += rate * (np.eye(count**2) - (transport + transport.T) / 2)
    spectrum = np.linalg.eigvalsh(lap)
    gap = spectrum[1]
    assert np.linalg.norm(lap @ initial) < 1e-13 and gap > 0.01
    bare = np.diag(data["raw_diagonal"])
    for i, j, value in data["raw_offdiagonal"]:
        bare[i, j] = bare[j, i] = value
    low, high = np.linalg.eigvalsh(bare)[[0, -1]]
    mean = np.trace(bare) / count
    variance = np.trace(bare @ bare) / count - mean**2
    assert low > 0
    result = []
    optical = []
    for scale in data["rate_multipliers"]:
        ham = scale * lap + np.kron(bare, I)
        levels, eigenvectors = np.linalg.eigh(ham)
        overlaps = eigenvectors.T @ initial
        weights = overlaps**2
        assert abs(sum(weights) - 1) < 1e-12
        assert np.isclose(weights @ levels, mean)
        assert np.isclose(weights @ (levels - mean)**2, variance)
        single_pair = np.zeros_like(initial)
        single_pair[0] = 1
        for vertex, vector in (("all_bare_pairs", initial), ("one_bare_pair", single_pair)):
            probe_weights = (eigenvectors.T @ vector)**2
            static = float(probe_weights @ (1 / levels))
            for frequency in (0.1, 0.25):
                response = float(probe_weights @ (levels / (levels**2 - frequency**2)))
                relative = response / static - 1
                assert 0 <= relative <= frequency**2 / (low**2 - frequency**2)
                optical.append({"rate_scale": scale, "vertex": vertex, "angular_frequency": frequency,
                                "static_area_susceptibility": static,
                                "subgap_area_susceptibility": response,
                                "relative_dispersion": relative})
        loss_ceiling = min(1.0, (mean - low) / (scale * gap))
        for t in data["dwell_times"]:
            evolved = eigenvectors @ (overlaps * np.exp(-1j * levels * t))
            common = np.vdot(initial, evolved)
            prob = abs(common)**2
            assert (1 - prob) < loss_ceiling + 1e-12
            # Actual kinetic energy paid by the moving controller on this response subspace.
            kinetic = float(scale * np.vdot(evolved, lap @ evolved).real)
            material = float(np.vdot(evolved, np.kron(bare, I) @ evolved).real)
            assert abs(kinetic + material - mean) < 1e-10
            result.append({"rate_scale": scale, "dwell": t, "return_probability": float(prob),
                           "conditional_phase_radians": float(np.angle(common)),
                           "orientation_energy": kinetic, "material_energy": material,
                           "uniform_all_time_loss_ceiling": float(loss_ceiling)})
    return {"number_of_explicit_orientations": math.factorial(axes) * 2**(axes-1),
            "distinct_area_labels": count, "response_matrix_dimension": count**2,
            "reachable_gap_at_unit_scale": float(gap), "raw_spectral_interval": [float(low), float(high)],
            "mean": float(mean), "variance": float(variance), "readings": result,
            "virtual_transition_area_response": optical}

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
