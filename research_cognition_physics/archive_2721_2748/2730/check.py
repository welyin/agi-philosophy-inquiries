"""Verify one batch of thermal marginals as a two-site event clock and energy probe."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
N = np.diag([0.0, 1.0])
NA = np.kron(N, np.eye(2))
NB = np.kron(np.eye(2), N)
XX = np.kron(X, X)
XY = np.kron(X, Y)


def spin(population):
    return np.diag([1 - population, population])


def pulse(angle, phase):
    coupling = np.zeros((4, 4), dtype=complex)
    coupling[1, 2] = np.exp(1j * phase)
    coupling[2, 1] = np.exp(-1j * phase)
    return (np.eye(4) + (math.cos(angle) - 1) * (coupling @ coupling)
            - 1j * math.sin(angle) * coupling)


def evolve(state, unitary):
    return unitary @ state @ unitary.conj().T


def expectation(state, operator):
    return float(np.trace(state @ operator).real)


def entropy(probabilities):
    positive = probabilities[probabilities > 1e-14]
    return float(-positive @ np.log(positive))


def binary_entropy(p):
    return entropy(np.array([1 - p, p]))


def evaluate():
    settings = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    q = settings["occupation_probability"]
    r = settings["modulus"]
    gap = settings["energy_gap"]
    prepare = pulse(math.pi / 4, settings["relative_phases"][2])
    inventories = np.kron(spin(q + r), spin(q - r))
    state = evolve(inventories, prepare)
    z = state[1, 2]
    assert np.allclose(evolve(state, prepare.conj().T), inventories, atol=1e-13)
    assert abs(z + 1j * r * np.exp(1j * settings["relative_phases"][2])) < 1e-13
    assert abs(expectation(state, NA) - q) < 1e-13
    assert abs(expectation(state, NB) - q) < 1e-13
    assert abs(state[3, 3] - (q * q - r * r)) < 1e-13
    for phase in settings["idle_elapsed_phases"]:
        delayed = evolve(state, np.diag(np.exp(-1j * phase * NB.diagonal())))
        read = expectation(delayed, XX) + 1j * expectation(delayed, XY)
        assert abs(read - 2 * z * np.exp(-1j * phase)) < 1e-13

    examples = []
    for angle in settings["pulse_angles"]:
        quadratures = []
        for phase in settings["relative_phases"]:
            gate = pulse(angle, phase)
            out = evolve(state, gate)
            qb = gap * (expectation(out, NB) - q)
            qa = gap * (expectation(out, NA) - q)
            predicted = -gap * math.sin(2 * angle) * (z * np.exp(-1j * phase)).imag
            assert abs(qb - predicted) < 1e-13 and abs(qa + qb) < 1e-13
            quadratures.append(qb)
        norm = math.hypot(*quadratures[:2])
        assert abs(norm - gap * r * abs(math.sin(2 * angle))) < 1e-13
        examples.append({"angle": round(angle, 10),
                         "Q_B_two_ports": [round(float(v), 10) or 0.0
                                           for v in quadratures[:2]],
                         "amplitude": round(norm, 10)})

    # Vary all allowed diagonal populations at fixed clock coherence.
    count = settings["n_grid"]
    floor = 2 * binary_entropy(q) - binary_entropy(q + r) - binary_entropy(q - r)
    assert abs(2 * binary_entropy(q) - entropy(np.linalg.eigvalsh(state)) - floor) < 1e-13
    for x in np.linspace(max(0, 2 * q - 1), q - r, count):
        test = np.diag([1 - 2 * q + x, q - x, q - x, x]).astype(complex)
        test[1, 2], test[2, 1] = z, z.conjugate()
        eig = np.linalg.eigvalsh(test)
        assert min(eig) >= -1e-13
        assert 2 * binary_entropy(q) - entropy(eig) >= floor - 1e-12

    product = np.kron(spin(q), spin(q))
    classical = np.diag([1 - q, 0, 0, q])
    assert 2 * binary_entropy(q) - entropy(classical.diagonal()) > floor
    for phase in settings["relative_phases"]:
        gate = pulse(math.pi / 4, phase)
        assert np.allclose(evolve(product, gate), product)
        assert np.allclose(evolve(classical, gate), classical)
    # An initial local occupation measurement kills z and all the directional current.
    dephased = np.diag(state.diagonal())
    gate = pulse(math.pi / 4, 0)
    assert abs(expectation(evolve(dephased, gate), NB) - q) < 1e-13
    return {"round": 2730, "beta_times_gap": round(math.log((1 - q) / q), 10),
            "q": q, "source_populations": [round(q + r, 10), round(q - r, 10)],
            "clock_visibility": round(2 * abs(z), 10),
            "minimizing_double_excitation_probability": round(q * q - r * r, 10),
            "minimum_mutual_information_nats": round(floor, 10),
            "admissible_diagonal_populations_checked": count,
            "exchange": examples, "max_absolute_source_imbalance_recovered": round(gap * r, 10),
            "same_temperature_product_invariant": True,
            "classically_correlated_stationary_blind_example": True,
            "hard_occupation_readout_before_exchange_kills_current": True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = (json.dumps(evaluate(), ensure_ascii=False, indent=2) + "\n").encode()
    path = HERE / "results.json"
    if args.check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("2730 verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
