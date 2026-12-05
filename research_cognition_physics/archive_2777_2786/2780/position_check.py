"""Build original relation endpoints with finite-duration steering and an actual local clock."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
C = 4.0
RAPIDITY = math.log(9 / 8)
BURN_TIME = 0.1
SAMPLES = 1024


def deploy(address, reverse_arm_gain=1.0):
    pos = np.zeros(3)
    elapsed = 0.0
    mass = 16.0
    emitted_energy = 0.0
    emitted_momentum = np.zeros(3)
    largest_shell_error = 0.0
    progress = np.linspace(0, 1, SAMPLES + 1)
    ramp = (1 - np.cos(np.pi * progress)) / 2
    for axis, dial in enumerate(address):
        direction = 1 if dial >= 0 else -1
        for sense, cruise in ((direction, abs(dial) / (C * math.sinh(RAPIDITY))),
                              (-direction, 0.0)):
            gain = 1.0 if sense == direction else reverse_arm_gain
            peak = gain * sense * RAPIDITY
            for start, finish in ((0, peak), (peak, 0)):
                theta = start + (finish - start) * ramp
                masses = mass * np.exp(-abs(theta - start))
                energy = masses * C**2 * np.cosh(theta)
                momentum = masses * C * np.sinh(theta)
                released = -np.diff(energy)
                recoil = -np.diff(momentum)
                assert np.min(released) >= -1e-12
                shell_error = np.max(np.abs(released - C * np.abs(recoil)))
                largest_shell_error = max(largest_shell_error, float(shell_error))
                emitted_energy += float(np.sum(released))
                emitted_momentum[axis] += np.sum(recoil)
                mass = float(masses[-1])
                dt = BURN_TIME / SAMPLES
                pos[axis] += dt * C * np.mean([np.sinh(theta[:-1]), np.sinh(theta[1:])], axis=0).sum()
                elapsed += dt * np.mean([np.cosh(theta[:-1]), np.cosh(theta[1:])], axis=0).sum()
                if start == 0:
                    pos[axis] += cruise * C * math.sinh(peak)
                    elapsed += cruise * math.cosh(peak)
    assert largest_shell_error < 2e-12
    assert np.linalg.norm(emitted_momentum) < 1e-10
    assert abs(emitted_energy + mass * C**2 - 16 * C**2) < 1e-9
    return pos, elapsed, mass


def run():
    fixture = json.loads((HERE.parent / "2777" / "inputs.json").read_text(encoding="utf8"))
    addresses = fixture["anchors"] + fixture["relation_docks"]
    errors = []
    times = []
    for address in addresses:
        pos, duration, mass = deploy(address)
        errors.append(float(np.linalg.norm(pos - address)))
        times.append(duration)
        assert abs(mass / 16 - math.exp(-12 * RAPIDITY)) < 1e-12
    assert max(errors) < 1e-12
    target = np.array(addresses[-1])
    faulty, _, _ = deploy(target, reverse_arm_gain=1.25)
    mismatch = float(np.linalg.norm(faulty - target))
    assert mismatch > 0.01
    return {"tested_original_addresses": len(errors), "largest_dock_error": max(errors),
            "clock_coordinate_durations": times, "retained_mass_fraction": mass / 16,
            "faulty_return_dock_error": mismatch}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "position_results.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    else:
        expected = json.loads(path.read_text(encoding="utf8"))
        for key in result:
            np.testing.assert_allclose(result[key], expected[key], atol=1e-11, rtol=1e-10)
    print("8 pre-registered addresses, recoil and clock checks passed")
