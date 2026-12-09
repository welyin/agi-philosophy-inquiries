"""Static force and the unrecovered field energy of a strictly local composite hop."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def grid(cfg, size):
    charge, stiffness = cfg["charge"], cfg["stiffness"]
    d = np.exp(-2j * np.pi * np.fft.fftfreq(size)) - 1
    d = [d[:, None, None], d[None, :, None], d[None, None, :]]
    k2 = sum(abs(v)**2 for v in d)
    inv = np.divide(1, k2, out=np.zeros_like(k2), where=k2 > 0)
    # Compute each of the three physical density correlations before adding them.
    composite = sum(abs(v * inv)**2 for v in d)
    assert np.allclose(composite, inv)
    potential = stiffness * charge**2 * np.fft.ifftn(composite).real[:, 0, 0]
    first, second = cfg["first_separation_cells"], cfg["second_separation_cells"]

    def outward_force(distance):
        return (potential[distance - 1] - potential[distance + 1]) / 2

    hop = cfg["hopping_axis"]
    defect = 0.
    for a in cfg["axes"]:
        change = d[a] * d[hop]
        # Compare the explicit local field kick with the energy-minimizing longitudinal response.
        for i in range(3):
            for j in range(3):
                local = ((i == a and j == hop) + (i == hop and j == a)) / 2
                longitudinal = d[i].conj() * d[j].conj() * change * inv**2
                defect += np.mean(abs(local - longitudinal)**2)
    jump_energy = stiffness * charge**2 * defect / 2
    assert math.isclose(jump_energy, stiffness * charge**2 * (5/6 + 1/(6*size**3)))
    return {"first_outward_force": float(outward_force(first)),
            "second_outward_force": float(outward_force(second)),
            "second_over_first": float(outward_force(second) / outward_force(first)),
            "energy_above_new_static_minimum_after_hop": float(jump_energy)}


def run(cfg):
    result = {str(size): grid(cfg, size) for size in cfg["box_sides"]}
    # Same packets, except the second is rotated by pi about the third spatial direction.
    orientation = np.diag([-1, -1, 1])
    coefficients = [float(np.trace(orientation) - n @ orientation @ n) for n in np.eye(3)]
    assert coefficients == [0., 0., -2.]
    return {"periodic_grids": result, "leading_aligned_orientation_coefficient": 2,
            "rotated_packet_directional_coefficients": coefficients,
            "one_cell_energy_in_infinite_medium": 5 * cfg["stiffness"] * cfg["charge"]**2 / 6}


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
