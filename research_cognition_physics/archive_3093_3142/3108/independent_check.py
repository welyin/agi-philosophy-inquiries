"""Finite SU(4) pulses, cyclic readout and a conditional optical holdout."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def pulse(zero, tangent, duration):
    term = np.outer(tangent, zero.conj())
    generator = 1j * (term - term.conj().T)
    energy, states = np.linalg.eigh(generator)
    gate = (states * np.exp(-1j * duration * energy)) @ states.conj().T
    assert np.isclose(np.linalg.det(gate), 1)
    evolved = gate @ zero
    assert np.allclose(evolved, math.cos(duration)*zero + math.sin(duration)*tangent)
    return evolved


def tritter(gram, occupations):
    # Fix one port orientation; conjugating the Fourier matrix swaps the signed readout.
    ports = np.repeat(range(3), occupations)
    matrix = np.exp(2j * np.pi * np.outer(range(3), range(3)) / 3) / math.sqrt(3)
    paths = list(itertools.permutations(range(3)))
    amplitudes = [np.prod([matrix[path[j], ports[j]] for j in range(3)]) for path in paths]
    probability = 0j
    for p, ap in zip(paths, amplitudes):
        for k, ak in zip(paths, amplitudes):
            interference = np.prod([gram[k[j], p[j]] for j in range(3)])
            probability += ap * ak.conjugate() * interference
    return float(probability.real / math.prod(math.factorial(i) for i in occupations))


def setting(angle, duration):
    e0, ex, ey, ez = np.eye(4, dtype=complex)
    w = math.sin(angle)
    vy = math.cos(angle)*ey + 1j*w*ex
    tangents = np.column_stack((ex, vy, ez))
    metric = tangents.conj().T @ tangents
    assert np.allclose(metric.real, np.eye(3)) and np.isclose(metric[0, 1].imag, w)
    px, py, _ = [pulse(e0, tangents[:, i], duration) for i in range(3)]
    vectors = np.column_stack([e0, px, py])
    gram = vectors.conj().T @ vectors
    invariant = gram[0,1] * gram[1,2] * gram[2,0]
    permutation_expectation = np.vdot(np.kron(np.kron(e0, px), py), np.kron(np.kron(px, py), e0))
    assert np.isclose(permutation_expectation, invariant)
    assert np.isclose(invariant.imag, math.sin(duration)**2 * math.cos(duration)**2 * w)
    p201, p210 = [tritter(gram, slots) for slots in [(2,0,1), (2,1,0)]]
    assert np.isclose(p201-p210, 2*math.sqrt(3)*invariant.imag/9)
    probabilities = [tritter(gram, (i, j, 3-i-j)) for i in range(4) for j in range(4-i)]
    assert np.isclose(sum(probabilities), 1) and min(probabilities) > -1e-13
    return {
        "oriented_J_xy": w,
        "three_pair_fidelities": [float(abs(gram[i,j])**2) for i,j in [(0,1), (1,2), (2,0)]],
        "bargmann_real_imag": [float(invariant.real), float(invariant.imag)],
        "oriented_phase_deg": float(np.rad2deg(np.angle(invariant))),
        "cycle_X_plus_Y_plus": [(1+float(invariant.real))/2, (1+float(invariant.imag))/2],
        "tritter_P201_P210": [p201, p210],
        "tritter_contrast": p201-p210
    }


def calculate():
    duration = math.pi/4
    settings = [setting(math.radians(i), duration) for i in (30, -30, 60)]
    first, conjugate, third = settings
    assert np.allclose(first["three_pair_fidelities"], conjugate["three_pair_fidelities"])
    ratio = (third["tritter_contrast"] / first["tritter_contrast"])**2
    assert np.isclose(ratio, 3)
    calibration = 0.025
    w1, w3 = first["oriented_J_xy"], third["oriented_J_xy"]
    competing = calibration*ratio + 0.4*w3**2*(w3**2-w1**2)
    return {
        "angles_deg": [30, -30, 60], "dimensionless_control_s": duration,
        "settings": settings,
        "hypothetical_optical_calibration_inverse_speed_squared_excess": calibration,
        "optical_holdout_ratio": ratio,
        "optical_holdout_excess": calibration*ratio,
        "held_polarization_speed_over_baseline": 1 / math.sqrt(1+calibration*ratio),
        "higher_invariant_competitor_holdout_excess": competing
    }


def rounded(x):
    if isinstance(x, dict):
        return {key: rounded(val) for key, val in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return float(f"{x:.11g}") if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = rounded(calculate())
    out = HERE / "independent_results.json"
    if args.check:
        assert json.loads(out.read_text(encoding="utf-8")) == data
        print("3108 independent: SU(4) pulses, oriented cycle, all ten tritter outputs, optical holdout verified")
    else:
        out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
