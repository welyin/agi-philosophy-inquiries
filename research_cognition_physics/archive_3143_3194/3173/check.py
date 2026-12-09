"""Gauge bridge between two recovered rings; one-particle contrast on filled rings."""
import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def propagator(eigenvalues, vectors, time):
    return (vectors * np.exp(-1j * time * eigenvalues)) @ vectors.conj().T


def time_integral(frequency, duration):
    arg = frequency * duration / 2
    return duration * np.exp(1j * arg) * np.sinc(arg / np.pi)


def bridge(q, order, electric_energy, filling):
    # Basis: both colors and both sites, repeated with every possible link momentum.
    h = np.zeros((4 * order, 4 * order), complex)
    for e in range(order):
        for mode in range(4):
            h[4 * e + mode, 4 * e + mode] = electric_energy * (1 - np.cos(2 * np.pi * e / order))
        for color in range(2):
            a = 4 * e + color
            b = 4 * ((e + q) % order) + 2 + color
            h[a, b] = h[b, a] = -1
    eig, vec = np.linalg.eigh(h)
    detuning = electric_energy * (1 - np.cos(2 * np.pi * q / order))
    frequency = np.hypot(1, detuning / 2)
    time = np.pi / (2 * frequency)
    u = propagator(eig, vec, time)
    rows = [4 * (q % order) + 2, 4 * (q % order) + 3]
    successful = u[np.ix_(rows, [0, 1])]
    assert np.allclose(successful, successful[0, 0] * np.eye(2), atol=1e-12)
    assert np.isclose(abs(successful[0, 0]) ** 2, 1 / frequency**2)
    # Check every other unregistered field value is absent, including initial source.
    allowed = [0, 1] + rows
    assert np.linalg.norm(np.delete(u[:, :2], allowed, axis=0)) < 1e-12
    # Draw the original local occupations of four independent equal-fill Fermi seas.
    both_ready = 0.0
    for config in range(16):
        flags = [(config >> bit) & 1 for bit in range(4)]
        if sum(flags[:2]) == 1 and sum(flags[2:]) == 0:
            both_ready += filling**sum(flags) * (1 - filling)**(4 - sum(flags))
    return {"preparation": both_ready, "conditional_delivery": 1 / frequency**2,
            "all_inputs_delivered": both_ready / frequency**2,
            "electric_energy_per_delivery_in_Jb": detuning,
            "electric_energy_per_prepared_input_in_Jb": detuning / frequency**2,
            "pulse_time_in_hbar_over_Jb": time, "forward_field_mod_12": q % order,
            "reverse_field_mod_12": (-q) % order}


def flight(n, k, c):
    q, order = c["charge"], c["order"]
    phase = np.exp(2j * np.pi * q * k / order)
    h = np.zeros((n, n), complex)
    for j in range(n):
        l = (j + 1) % n
        h[l, j] = -phase if l == 0 else -1
        h[j, l] = h[l, j].conjugate()
    eig, vec = np.linalg.eigh(h)
    t = c["duration_Jt_over_hbar"]
    omega = c["support_angular_frequency_hbar_over_J"]
    x = c["reaction_bond"]
    b = np.zeros_like(h)
    b[x+1, x], b[x, x+1] = h[x+1, x], h[x, x+1]
    evolution = propagator(eig, vec, t)
    wave = evolution[:, 0]
    # Independent finite plane-wave sum with the measured seam twist.
    mom = (2 * np.pi * np.arange(n) - np.angle(phase)) / n
    fourier = np.exp(1j * np.outer(np.arange(n), mom)) @ np.exp(2j * t * np.cos(mom)) / n
    assert np.allclose(wave, fourier, atol=1e-12)
    # Pauli: an empty-site projection sends all occupied receiver orbitals into the
    # site's orthogonal complement.  After orthogonalization add the original particle.
    occ = int(n * c["occupation_fraction"])
    old = vec[:, :occ].copy()
    old[0, :] = 0
    background, _ = np.linalg.qr(old)
    added = np.column_stack((background, np.eye(n)[:, 0]))
    assert np.allclose(added.conj().T @ added, np.eye(occ + 1))
    contrast = evolution @ (added @ added.conj().T - background @ background.conj().T) @ evolution.conj().T
    assert np.allclose(contrast, np.outer(wave, wave.conj()))
    a = vec[0].conj()
    coeff = np.outer(a.conj(), a) * (vec.conj().T @ b @ vec)
    delta = eig[:, None] - eig[None, :]
    cos_kernel = (np.exp(1j*omega*t)*time_integral(delta-omega, t)
                  + np.exp(-1j*omega*t)*time_integral(delta+omega, t))/2
    impulse = np.sum(coeff * cos_kernel).real
    # Gauss-Legendre time integration cross-check independent of sine denominator.
    nodes, weights = np.polynomial.legendre.leggauss(48)
    times = (1+nodes)*t/2
    history = vec @ (a[:,None]*np.exp(-1j*np.outer(eig,times)))
    bs = np.sum(history.conj()*(b@history), axis=0).real
    assert np.isclose(impulse, t/2*np.dot(weights, bs*np.cos(omega*(t-times))), atol=1e-12)
    return {"excess_at_neighbor": abs(wave[c["arrival_site"]])**2,
            "excess_bond_energy_in_J": np.trace(b @ contrast).real,
            "support_impulse_linear_coefficient_in_hbar_lambda": impulse,
            "total_excess_particles": float(np.trace(contrast).real)}


def compute(c):
    old = json.loads((HERE / c["initial_model"]).read_text(encoding="utf-8"))
    assert old["one_port_finite_u"]["split_interval_J"][0] > 0
    assert old["one_port_finite_u"]["u_over_J"] == c["addressed_density_contact_over_J"]
    rows = {f"{n},{k}": flight(n, k, c) for n, k in c["rings"]}
    for n, a, b in ((8, 4, 8), (16, 2, 10)):
        left, right = rows[f"{n},{a}"], rows[f"{n},{b}"]
        assert np.isclose(left["excess_at_neighbor"], right["excess_at_neighbor"])
        for key in ("excess_bond_energy_in_J", "support_impulse_linear_coefficient_in_hbar_lambda"):
            assert np.isclose(left[key], -right[key]) and abs(left[key]) > 1e-5
    sine = np.sin(2*np.pi*c["charge"]*4/c["order"])
    joint = {kind: sine*rows[f"8,{k}"]["excess_bond_energy_in_J"]
             for kind,k in (("opposite",8),("equal",4))}
    return {"bridge": bridge(c["charge"], c["order"], c["electric_U_over_bridge_hopping"], c["occupation_fraction"]),
            "conditional_receiver_minus_sham": rows, "source_sine_times_bond_contrast_in_J": joint}


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    return round(float(value), 10) if isinstance(value, (float, np.floating)) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = rounded(compute(json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))))
    out = HERE / "results.json"
    if args.check:
        assert result == json.loads(out.read_text(encoding="utf-8"))
        print("3173 OK")
    else:
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
