"""2640. Distinguish an imported phase from a phase written inside a paid closed shell."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TARGET = HERE / "independent_results.json"


def projector(vector):
    return np.outer(vector, vector.conj())


def energy_blocks(matrix, energies):
    return matrix * np.equal.outer(energies, energies)


def distance(delta):
    return float(np.abs(np.linalg.eigvalsh(delta)).sum() / 2)


def tidy(value):
    return round(float(value), 12)


def imported(dimension, overlap):
    # The inaccessible marker vectors have constant off-diagonal inner product.
    amplitude = np.sin(np.pi * np.arange(1, dimension + 1) / (dimension + 1))
    amplitude /= np.linalg.norm(amplitude)
    gram = overlap * np.ones((dimension, dimension)) + (1 - overlap) * np.eye(dimension)
    local_reference = projector(amplitude) * gram
    local_reference = local_reference.astype(complex)
    phase = np.exp(1j * np.arange(dimension) ** 2 / 7)
    local_reference *= np.outer(phase, phase.conj())

    rail_flip = np.array([[0, 1], [1, 0]])
    energies = np.arange(dimension)[None, :] + np.arange(2)[:, None]
    delta = energy_blocks(np.kron(rail_flip, local_reference), energies.ravel())
    measured = distance(delta)
    predicted = float(np.abs(np.diag(local_reference, 1)).sum())
    path = np.diag(np.ones(dimension - 1), 1) / 2
    upper = float(np.max(np.linalg.eigvalsh(path + path.T)))
    assert np.isclose(upper, math.cos(math.pi / (dimension + 1)))
    assert np.isclose(measured, predicted) and np.isclose(measured, overlap * upper)
    return {"rail_distance": tidy(measured), "best_equal_prior_success": tidy((1 + measured) / 2)}


def closed(dimension, vacuum_weight):
    # Basis order photon, ladder, old partner. The two excited ladder labels carry
    # an arbitrary coherent old-partner correlation, inaccessible to the circuit.
    old_dimension = 2
    support = np.zeros((dimension, old_dimension), dtype=complex)
    support[0] = [math.sqrt(vacuum_weight), 0]
    if dimension == 2:
        support[1, 1] = math.sqrt(1 - vacuum_weight)
    else:
        support[1] = np.array([1, 1j]) * math.sqrt(1 - vacuum_weight) / 2
        support[2] = np.array([1j, 1]) * math.sqrt(1 - vacuum_weight) / 2
    assert np.isclose(np.linalg.norm(support), 1)
    initial = np.kron([1, 0], support.ravel())

    size = 2 * dimension
    balanced = np.eye(size)
    repay = np.eye(size)
    for level in range(1, dimension):
        sector = np.ix_([level, dimension + level - 1], [level, dimension + level - 1])
        balanced[sector] = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
        repay[sector] = [[0, 1], [1, 0]]
    energies = (np.arange(dimension)[None, :] + np.arange(2)[:, None]).ravel()
    assert np.allclose(energy_blocks(balanced, energies), balanced)
    assert np.allclose(energy_blocks(repay, energies), repay)
    eye_old = np.eye(old_dimension)
    prepared = np.kron(balanced, eye_old) @ initial
    phase_flip = np.repeat([1, -1], dimension * old_dimension)
    ray_outputs = []
    local_states = []
    for sign in (1, -1):
        encoded = prepared if sign == 1 else phase_flip * prepared
        local = encoded.reshape(size, old_dimension)
        local_states.append(energy_blocks(local @ local.conj().T, energies))
        ray_outputs.append(np.kron(balanced, eye_old) @ encoded)
    visible = distance(local_states[0] - local_states[1])
    assert np.isclose(visible, 1 - vacuum_weight)

    project_b = np.diag(np.repeat([0, 1], dimension * old_dimension))
    p_b_minus = float(np.vdot(ray_outputs[1], project_b @ ray_outputs[1]).real)
    assert np.isclose(p_b_minus, visible)
    assert np.linalg.norm(project_b @ ray_outputs[0]) < 1e-12
    if vacuum_weight == 0:
        for sign, ray in zip((1, -1), ray_outputs):
            # Copy the rail to a blank energy-degenerate bit before conditional repayment.
            first = ray - project_b @ ray
            second = np.kron(repay, eye_old) @ project_b @ ray
            actual = np.stack([first, second])
            expected = np.stack([initial, np.zeros_like(initial)])
            if sign == -1:
                expected = expected[::-1]
            assert np.linalg.norm(actual - expected) < 1e-12
    return {"p0": tidy(vacuum_weight), "rail_plus_ladder_distance": tidy(visible),
            "equal_prior_success": tidy((1 + visible) / 2),
            "detected_minus_at_output_b": tidy(p_b_minus),
            "all_original_partner_correlations_restored_both_signs": vacuum_weight == 0}


def calculate():
    imported_tests = {str(d): {str(c): imported(d, c) for c in (0, 0.5, 1)}
                      for d in (2, 3, 5, 8)}
    setup = json.loads((HERE.parent / "../archive_2596_2637/2630" / "inputs.json").read_text(encoding="utf-8"))
    receiver_low = 1 - Fraction(setup["receiver_high"])
    rates = {}
    for label, contact in zip(("2631", "2630"), setup["contacts"][:2]):
        rates[label] = receiver_low * Fraction(contact["source_high"]) * Fraction(contact["exchange_probability"])
    assert rates == {"2631": Fraction(6, 35), "2630": Fraction(27, 245)}
    return {"round": 2640, "external_phase": imported_tests,
            "internal_phase": [closed(4, p) for p in (0, 0.2, 1)],
            "two_level_internal_energy_eigenstate": closed(2, 0),
            "advantage_excess_over_half_per_accepted_contact": {
                k: str(q / 2) for k, q in rates.items()},
            "difference_of_those_advantages": str((rates["2631"] - rates["2630"]) / 2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opt = parser.parse_args()
    data = calculate()
    raw = (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    if opt.check:
        assert json.loads(TARGET.read_text(encoding="utf-8")) == data
    else:
        TARGET.write_bytes(raw)
    print("2640 independent", hashlib.sha256(raw).hexdigest()[:12])
