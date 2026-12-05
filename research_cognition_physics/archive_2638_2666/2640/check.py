"""Replay a tagged five-level contact, a paid two-rail emitter and a Ramsey reader."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def pure(vector):
    return np.outer(vector, vector.conj())


def check_emitter(weight, phase):
    material = np.eye(5, dtype=complex)
    vac, rail_a, rail_b = np.eye(3, dtype=complex)
    pulse = math.sqrt(weight) * rail_a + np.exp(1j * phase) * math.sqrt(1 - weight) * rail_b
    emission = np.eye(15, dtype=complex)
    for j in range(2):
        before = np.kron(material[3 + j], vac)
        after = np.kron(material[j], pulse)
        emission -= pure(before - after)
    free_energies = np.repeat([0., 0., 0., 1., 1.], 3) + np.tile([0., 1., 1.], 5)
    assert np.allclose(emission.conj().T @ emission, np.eye(15))
    assert np.allclose(emission * free_energies[:, None], emission * free_energies[None, :])
    # An inaccessible partner holds both branches of the receiver high doublet.
    reference = np.eye(2, dtype=complex)
    before = sum(np.kron(reference[j], np.kron(material[3 + j], vac)) for j in range(2)) / math.sqrt(2)
    after = sum(np.kron(reference[j], np.kron(material[j], pulse)) for j in range(2)) / math.sqrt(2)
    assert np.allclose(np.kron(np.eye(2), emission) @ before, after)
    return pulse


def ramsey(pulse, phi):
    paths = np.ones(2) / math.sqrt(2)
    conditional_phase = np.diag(np.exp(1j * phi * np.array([0, 0, 0, 1, 0, 0])))
    joint = (conditional_phase @ np.kron(pulse, paths)).reshape(3, 2)
    probe = joint.T @ joint.conj()
    remaining_pump = joint @ joint.conj().T
    coherence = 2 * probe[1, 0]
    relative_visibility = abs(remaining_pump[1, 2] / (pulse[1] * pulse[2].conjugate()))
    tagged_path_distance = abs(math.sin(phi / 2))
    assert abs(relative_visibility ** 2 + tagged_path_distance ** 2 - 1) < 1e-12
    return coherence


def contact_from_matrix(v, b, eta):
    weights = lambda h: np.array([(1-h)/3] * 3 + [h/2] * 2, dtype=float)
    swap = np.eye(25).reshape(5, 5, 25).transpose(1, 0, 2).reshape(25, 25)
    unitary = math.sqrt(1 - eta) * np.eye(25) + 1j * math.sqrt(eta) * swap
    counts = np.zeros(3)
    for i, first in enumerate(weights(v)):
        for j, second in enumerate(weights(b)):
            for k in range(5):
                for ell in range(5):
                    amplitude = unitary[5*k+ell, 5*i+j]
                    change = int(j >= 3) - int(ell >= 3)
                    if abs(amplitude):
                        assert change == int(k >= 3) - int(i >= 3)
                    counts[change + 1] += first * second * abs(amplitude) ** 2
    return counts


def run():
    settings = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    weight, initial = Fraction(settings["selected_rail_weight"]), Fraction(settings["receiver_high"])
    pulse = check_emitter(float(weight), settings["rail_phase_radians"])
    for phi in settings["ramsey_pulse_angles"]:
        assert abs(ramsey(pulse, phi) - (1 - float(weight) + float(weight) * np.exp(1j * phi))) < 1e-12
    records = {}
    for label, pair in settings["source_high_and_exchange"].items():
        b, eta = map(Fraction, pair)
        plus, minus = eta * (1 - initial) * b, eta * initial * (1 - b)
        zero = 1 - plus - minus
        assert np.allclose(contact_from_matrix(float(initial), float(b), float(eta)),
                           list(map(float, [minus, zero, plus])))
        gain = plus - minus
        mean_count = plus * weight
        final_receiver = initial + gain - plus
        assert final_receiver + plus == Fraction(1, 5)
        coherence = 1 - 2 * mean_count
        assert abs((1 - float(plus) + float(plus) * ramsey(pulse, math.pi)) - float(coherence)) < 1e-12
        records[label] = {k: str(v) for k, v in {
            "plus": plus, "minus": minus, "zero": zero, "mean_contact_quanta": gain,
            "mean_receiver_quanta_after_emission": final_receiver, "mean_pump_quanta": plus,
            "mean_rail_A_count": mean_count, "rail_A_count_variance": mean_count * (1 - mean_count),
            "whole_trial_ramsey_X": coherence}.items()}
    gap = Fraction(records["B"]["whole_trial_ramsey_X"]) - Fraction(records["A"]["whole_trial_ramsey_X"])
    assert gap == Fraction(9, 98)
    return {"ensembles": records, "ramsey_contrast_gap": str(gap),
            "per_ensemble_certified_error_strictly_below": str(gap / 2),
            "emitted_rail_A_variance": str(weight * (1 - weight)),
            "on_emission_total_number_variance": 0, "on_emission_mean_annihilator": 0,
            "energy_conserving_tagged_transfer_and_doublet_purification": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    path = HERE / "results.json"
    if args.check:
        assert result == json.loads(path.read_text(encoding="utf-8"))
    else:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2640 main PASS", hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
