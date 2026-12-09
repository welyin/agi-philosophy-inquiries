"""Independent two-support recoil audit. No main-round data or program is imported."""
import argparse
import json
from pathlib import Path

import numpy as np


def result():
    excitation = np.diag([0, 1, 1, 2])
    left = np.diag([0, 0, 1, 1])
    right = excitation - left
    # The basis |01>, |10> carries one total excitation.
    sectors = np.ix_([1, 2], [1, 2])
    hadamard = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    exchange = np.eye(4, dtype=complex)
    exchange[sectors] = -1j * hadamard
    assert np.allclose(exchange @ excitation, excitation @ exchange)
    assert np.allclose(exchange.conj().T @ exchange, np.eye(4))

    a, b = np.sin(np.pi / 8), np.cos(np.pi / 8)
    ket = np.array([0, a, b, 0], dtype=complex)
    coherent = np.outer(ket, ket.conj())
    dephased = np.diag(np.diag(coherent))
    harmonics = np.array([-1, 0, 1])
    phase_angles = 2 * np.pi * np.arange(5) / 5

    def scan(rho, theta):
        mark = np.diag(np.exp(1j * theta * np.diag(left)))
        return np.trace(mark @ exchange @ mark.conj().T @ rho @ exchange.conj().T)

    def weights(rho):
        measurements = np.array([scan(rho, theta) for theta in phase_angles])
        spectrum = np.exp(-1j * np.outer(harmonics, phase_angles)) @ measurements / 5
        assert max(abs(spectrum.imag)) < 1.e-12
        return spectrum.real

    coherent_weights, tpm = weights(coherent), weights(dephased)
    assert np.allclose(coherent_weights, [(1+np.sqrt(2))/4, 1/2, (1-np.sqrt(2))/4])
    projections = [np.diag(np.diag(left) == j) for j in (0, 1)]
    direct = np.zeros(3)
    for j, pj in enumerate(projections):
        for k, pk in enumerate(projections):
            conditional = pk @ exchange @ pj
            direct[k-j+1] += np.trace(conditional @ coherent @ conditional.conj().T).real
    assert np.allclose(tpm, direct)
    final_coherent = exchange @ coherent @ exchange.conj().T
    final_tpm = exchange @ dephased @ exchange.conj().T
    true_mean = np.trace(left @ (final_coherent - coherent)).real
    assert np.isclose(coherent_weights @ harmonics, true_mean)
    assert np.isclose(np.trace(right @ (final_coherent - coherent)).real, -true_mean)
    critical_vis = a/b
    assert abs(weights(critical_vis * coherent + (1-critical_vis)*dephased)[2]) < 1.e-12

    # Two complete opposite transfers X,X. Mislabel just the first interval.
    flip = np.eye(4)
    flip[sectors] = [[0, 1], [1, 0]]
    init = np.eye(4)[:, 1]
    angles = [0.31, 0.83, 2.0]
    for theta in angles:
        tag = np.diag(np.exp(1j*theta*np.diag(left)))
        flip_tag = tag @ flip @ tag.conj().T
        marked_all = init.conj() @ flip_tag @ flip_tag @ init
        marked_one = init.conj() @ flip @ flip_tag @ init
        assert np.isclose(marked_all, 1)
        assert np.isclose(marked_one, np.exp(1j*theta))
    def clean(x):
        return round(float(x), 12)
    return {"round": 3091, "harmonics_hbar": harmonics.tolist(),
            "coherent_weights": list(map(clean, coherent_weights)),
            "two_projection_probabilities": list(map(clean, tpm)),
            "mean_direct_transfer_hbar": clean(true_mean),
            "mean_two_projection_transfer_hbar": clean(tpm @ harmonics),
            "p_final_left_one_original": clean(np.trace(left @ final_coherent).real),
            "p_final_left_one_after_initial_projection": clean(np.trace(left @ final_tpm).real),
            "coherence_visibility_critical": clean(critical_vis),
            "true_two_pulse_net_recoil_hbar": 0, "partially_marked_apparent_recoil_hbar": 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    values = result()
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == values
        print("3091 independent recoil/coherence audit passed")
    else:
        path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")

