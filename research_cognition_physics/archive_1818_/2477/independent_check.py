"""Independent three-share interference, erasure and two-station source checks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ENERGY = np.array([[11, 18, 10], [14, 10, 15], [7, 12, 16]], dtype=float)


def code_bell():
    state = np.zeros((2, 3, 3, 3), dtype=complex)
    for k in range(2):
        for t in range(3):
            state[k, t, (t + k) % 3, (t + 2 * k) % 3] = 1 / np.sqrt(6)
    return state


def expose(state, kernel, orientation, offset):
    """Three relabel/expose/undo cycles on the occupied shared stations."""
    state = state.copy()
    for r in range(3):
        moved = np.roll(state, r, axis=(1, 2, 3))
        for b in range(3):
            moved[:, :, b, :] *= kernel[:, (orientation * b + offset) % 3][None, :, None]
        state = np.roll(moved, -r, axis=(1, 2, 3))
    return state


def surviving_fidelity(state, erased, expected_phase):
    # A reversible decoding of the two surviving shares maps them to the
    # logical coordinate and a copy of the lost coordinate. Trace both syndromes.
    kept = [i for i in range(3) if i != erased]
    joint = np.zeros((2, 3, 3, 3), dtype=complex)
    for a, b, c in np.ndindex(3, 3, 3):
        coords = (a, b, c)
        i, j = kept
        k = ((coords[j] - coords[i]) * pow(j - i, -1, 3)) % 3
        lost_copy = (coords[i] + (erased - i) * k) % 3
        joint[:, k, lost_copy, coords[erased]] += state[:, a, b, c]
    projected = (joint[0, 0] + np.conj(expected_phase) * joint[1, 1]) / np.sqrt(2)
    return float(np.vdot(projected, projected).real)


def double_center(values):
    return values - values.mean(axis=0) - values.mean(axis=1)[:, None] + values.mean()


def calibrate(energy, duration):
    seed = code_bell()
    kernel = np.exp(-1j * energy * duration / 3)
    families = {}
    fidelities = []
    measured = []
    for orientation in (1, -1):
        slopes = []
        for first in (0, 1):
            offset = first if orientation == 1 else first + 1
            state = expose(seed, kernel, orientation, offset)
            amp = [np.vdot(seed[k], state[k]) for k in (0, 1)]
            phase = amp[1] / amp[0]
            assert abs(abs(phase) - 1) < 1e-12
            slopes.append(float(-orientation * np.angle(phase) / duration))
            fidelities.extend(surviving_fidelity(state, j, phase) for j in range(3))
        d0, d1 = slopes
        families[orientation] = np.array([-(2*d0+d1), d0-d1, d0+2*d1]) / 3
        measured.extend(slopes)
    rebuilt = np.empty((3, 3))
    for a, b in np.ndindex(3, 3):
        rebuilt[a, b] = families[1][(b-a) % 3] + families[-1][(b+a) % 3]
    assert np.allclose(rebuilt, double_center(energy), atol=1e-12)
    assert min(fidelities) > 1 - 1e-12
    return rebuilt, measured


def wrapped_alias():
    root = np.exp(2j * np.pi / 3)
    kernel = root ** np.outer(np.arange(3), np.arange(3))
    seed = code_bell()
    worst = 0.
    for orientation in (1, -1):
        for offset in range(3):
            state = expose(seed, kernel, orientation, offset)
            worst = max(worst, 1 - abs(np.vdot(seed, state))**2)
    cross = kernel[0, 0] * kernel[1, 1] / (kernel[0, 1] * kernel[1, 0])
    assert worst < 1e-12 and abs(cross - root) < 1e-12
    # Same material kernel at shorter dwell; the unwrapped interaction is visible.
    energies = 2 * np.pi * np.outer(np.arange(3), np.arange(3)) / 3
    _, short = calibrate(energies, 0.09)
    assert max(abs(x) for x in short) > 2
    return round(float(np.angle(cross)), 9), format_numbers(short)


def dirty_bus(theta):
    shift = np.roll(np.eye(3, dtype=complex), 1, axis=0)
    exposure = np.diag([np.exp(1j*theta), 1, 1])
    blocks = []
    for a, b in np.ndindex(3, 3):
        relative = np.linalg.matrix_power(shift, (a - b) % 3)
        block = relative.conj().T @ exposure @ relative
        assert np.allclose(block[:, 0], np.eye(3)[:, 0] * np.exp(1j*theta*(a==b)))
        blocks.append(block)
    overlap = np.trace(blocks[0].conj().T @ blocks[1]) / 3
    assert abs(overlap - (1+2*np.cos(theta))/3) < 1e-12
    dets = np.array([np.linalg.det(block) for block in blocks])
    assert np.allclose(dets, np.exp(1j*theta))
    return round(float(overlap.real), 9)


def format_numbers(values):
    return np.asarray(values, dtype=float).round(9).tolist()


def main():
    rebuilt, slopes = calibrate(ENERGY, 0.12)
    same, _ = calibrate(ENERGY + np.array([2,-3,1])[:,None] + [4,-2,0], 0.12)
    assert np.allclose(same, rebuilt)
    alias_phase, short = wrapped_alias()
    held = rebuilt[0,0] + rebuilt[1,2] - rebuilt[0,2] - rebuilt[1,0]
    assert abs(held-2) < 1e-12
    results = {
        "independent_energy_grid": ENERGY.astype(int).tolist(),
        "positive_then_negative_shift_slopes": format_numbers(slopes),
        "recovered_connected_energy": format_numbers(rebuilt),
        "unfitted_00_12_minus_02_10": round(float(held), 9),
        "erasures_after_complete_triple_cycle": {"tested": 12, "ideal_fidelity": 1},
        "aliased_plaquette_phase_rad": alias_phase,
        "alias_short_total_dwell_0.09_signed_slopes": short,
        "dirty_qutrit_maximally_entangled_bus_relative_overlap_at_pi_over_4": dirty_bus(np.pi/4),
    }
    payload = (json.dumps(results, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise ValueError("Independent saved results differ")
    else:
        path.write_bytes(payload)
    print("2477 independent OK", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
