"""A finite, momentum-conserving force port on the two actual exchange bonds."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def evolution(h, t):
    energies, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j * t * energies)) @ vectors.conj().T


def swap(i, j):
    matrix = np.zeros((16, 16))
    for col in range(16):
        bits = list(f"{col:04b}")
        bits[i], bits[j] = bits[j], bits[i]
        matrix[int("".join(bits), 2), col] = 1
    return matrix


def real_mean(psi, op):
    value = np.vdot(psi, op @ psi)
    assert abs(value.imag) < 2e-11
    return value.real


def encode_material():
    # For four spins 1/2, S_tot^2 = sum_{i<j} S_ij, with S_ij the transposition.
    total = sum(swap(i, j) for i in range(4) for j in range(i + 1, 4))
    energies, vectors = np.linalg.eigh(total)
    code = vectors[:, abs(energies) < 1e-9]
    assert code.shape == (16, 2)
    p, q = (code.T @ m @ code for m in (swap(0, 1), swap(1, 2)))
    seed = code.T @ np.eye(16)[:, 6]  # Actual four labels 0110 at the paid material port.
    seed /= np.linalg.norm(seed)
    assert np.allclose(q @ seed, seed)
    assert np.allclose(p @ q + q @ p, -np.eye(2))
    return p, q, seed


def rounded(x):
    return round(float(x), 9) + 0.


def run():
    p, q, seed = encode_material()
    eye, x = np.eye(2), np.array([[0, 1], [1, 0]])
    p_fixed = np.kron(p, eye)
    exchange = p_fixed + np.kron(q, x)
    t, strength, inertia_energy = np.pi/2, .12, .16
    # m labels two distinguishable rotors in |m,-m>, with physical hard stops.
    m = np.arange(-2, 3)
    n = np.diag(m)
    raising = np.diag(np.ones(len(m)-1), -1)
    sine = (raising - raising.T)/(2j)
    cosine = (raising + raising.T)/2
    assert np.allclose(1j * (sine @ n - n @ sine), -cosine)
    rotor = np.array([0, 1, np.sqrt(2), 1, 0])/2
    idle = np.kron(exchange, np.eye(len(m))) + np.kron(np.eye(4), inertia_energy*n@n)
    interaction = np.kron(p_fixed, sine)
    kick = evolution(idle + strength*interaction, t)
    read_heat = np.kron(np.eye(2), np.diag([0, 1]))
    read_n = np.kron(np.eye(4), n)
    read_heat_n = np.kron(read_heat, n)
    read_heat_op = np.kron(read_heat, np.eye(len(m)))
    prob_joint = np.kron(read_heat, np.diag((m > 0).astype(float)))
    pointer_parity = np.kron(np.eye(4), np.fliplr(np.eye(len(m))))
    assert np.allclose(pointer_parity@idle@pointer_parity, idle)
    assert np.allclose(pointer_parity@interaction@pointer_parity, -interaction)
    nodes, weights = np.polynomial.legendre.leggauss(48)
    rows, linear_predictions = {}, {}
    error_bound = 2*(strength*t)**3/3
    for phase in (1, -1):
        matter = evolution(p, phase*np.pi/4) @ seed
        body = np.kron(matter, [1., 0.])
        psi = np.kron(body, rotor)
        final = kick @ psi
        predicted_momentum = 0.
        for node, weight in zip(nodes, weights):
            s = t*(1+node)/2
            free_matter = evolution(exchange, s) @ body
            predicted_momentum -= (strength*t*weight/2 * real_mean(free_matter, p_fixed)
                                   * np.cos(inertia_energy*s)/np.sqrt(2))
        momentum = real_mean(final, read_n)
        assert abs(momentum - predicted_momentum) <= error_bound
        opposite = evolution(idle - strength*interaction, t) @ psi
        assert np.isclose(real_mean(opposite, read_n), -momentum)
        switch_work = strength*(real_mean(psi, interaction)-real_mean(final, interaction))
        assert np.isclose(real_mean(final, idle)-real_mean(psi, idle), switch_work)
        unperturbed = evolution(exchange, t) @ body
        assert np.isclose(real_mean(unperturbed, read_heat), .5)
        rows[str(phase)] = {
            "left_impulse": rounded(momentum), "right_impulse": rounded(-momentum),
            "left_impulse_from_calibrated_uncoupled_evolution": rounded(predicted_momentum),
            "spin_heat_bare_energy_change_plus_rotor_kinetic_equals_switch_work": rounded(switch_work),
            "heat_pays_three_probability": rounded(real_mean(final, read_heat_op)),
            "heat_pays_three_and_left_m_positive_probability": rounded(real_mean(final, prob_joint)),
            "unconditional_mean_of_m_times_three_cell_flag": rounded(real_mean(final, read_heat_n))}
        linear_predictions[phase] = predicted_momentum
    contrast = abs(linear_predictions[1] - linear_predictions[-1])
    assert contrast > 2*error_bound
    return {"units": "J=hbar=1; impulses in hbar; duration pi/2", "relative_coupling": strength,
            "two_rotor_kinetic_coefficient": inertia_energy,
            "absolute_single_preparation_impulse_bound": rounded(error_bound),
            "minimum_signed_separation_from_linear_bound": rounded(contrast - 2*error_bound),
            "finite_pointer": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    data = run()
    path = HERE / "independent_results.json"
    blob = (json.dumps(data, indent=2) + "\n").encode()
    if cli.parse_args().check:
        if json.loads(path.read_bytes()) != data:
            raise ValueError("Changed independent force-port result")
    else:
        path.write_bytes(blob)
    print("2249 independent", hashlib.sha256(blob).hexdigest()[:12])
