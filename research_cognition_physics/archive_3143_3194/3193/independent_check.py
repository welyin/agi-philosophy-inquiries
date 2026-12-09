"""Fluxoid source, superconducting return, and two free charged shells."""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path


def solve(matrix, rhs):
    rows = [[F(x) for x in row] + [F(y)] for row, y in zip(matrix, rhs)]
    for j, pivot in enumerate(rows):
        # Positive leading pivots certify positive definiteness before scaling.
        scale = pivot[j]
        assert scale > 0
        rows[j] = [x / scale for x in pivot]
        for i, row in enumerate(rows):
            if i != j:
                rows[i] = [a - row[j]*b for a, b in zip(row, rows[j])]
    return [row[-1] for row in rows]


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def calculate():
    geometry = [[6, 4, 1, 2], [4, 6, 3, F(1, 2)], [1, 3, 8, 0], [2, F(1, 2), 0, 8]]
    kinetic = [4, 2, 8, 8]
    charges = [-6, 6]
    drive = [1, 0, 0, 0]
    solve(geometry, drive)
    total = [[element + (kinetic[i] if i == j else 0) for j, element in enumerate(row)]
             for i, row in enumerate(geometry)]
    currents = solve(total, drive)
    flux = [dot(row, currents) for row in geometry]
    mechanical = [F(q, 2)*kinetic[i]*currents[i] for i, q in enumerate(charges, 2)]
    assert all(impulse == -F(q, 2)*flux[i]
               for i, (q, impulse) in enumerate(zip(charges, mechanical), 2))
    assert solve(total, [-1, 0, 0, 0]) == [-x for x in currents]
    nonloading = solve([row[:2] for row in total[:2]], [1, 0])
    test_flux = [dot(row[:2], nonloading) for row in geometry[2:]]
    test_impulse = [-F(q, 2)*pickup for q, pickup in zip(charges, test_flux)]
    energy = sum(kinetic[i]*currents[i]**2 + currents[i]*flux[i] for i in range(4)) / 2
    assert energy == currents[0] / 2
    return {"unit": "flux step Phi_pair, all inductances in the same chosen L0",
            "weak_probe_flux_fractions": list(map(str, test_flux)),
            "weak_probe_neutral_packet_impulse_hbar": str(sum(test_impulse)),
            "loaded_current_changes_in_Phi_over_L0": list(map(str, currents)),
            "actual_shell_flux_steps_in_Phi_pair": list(map(str, flux[2:])),
            "shell_mechanical_impulses_hbar": list(map(str, mechanical)),
            "total_neutral_shell_impulse_hbar": str(sum(mechanical)),
            "stored_energy_from_rest_in_Phi_squared_over_L0": str(energy)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = calculate()
    if args.check:
        assert output == json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
    else:
        print(json.dumps(output, indent=2))
