"""Finite spin modules, two chiralities, and charge-resolved tunnelling."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


PAULI = (
    np.array([[0, 1], [1, 0]]),
    np.array([[0, -1j], [1j, 0]]),
    np.diag([1, -1]),
)


def spin_matrices(size):
    spin = (size - 1) / 2
    magnetic = np.arange(size) - spin
    raising = np.diag(np.sqrt((spin - magnetic[:-1]) * (spin + magnetic[:-1] + 1)), -1)
    return (raising + raising.T) / 2, (raising - raising.T) / (2j), np.diag(magnetic)


def spin_dot(components):
    return sum(np.kron(sigma, orbital) for sigma, orbital in zip(PAULI, components))


def multiplets(eigenvalues):
    result = []
    for energy in np.sort(eigenvalues):
        if result and abs(energy - result[-1]["E_R"]) < 1e-7:
            result[-1]["degeneracy"] += 1
        else:
            result.append({"E_R": 0.0 if abs(energy) < 1e-9 else round(float(energy), 9),
                           "degeneracy": 1})
    return result


def pulsed(eigenvalues, eigenvectors, chirality, duration, pulse_angle):
    # H on reservoir + sample = [[0,hI],[hI,D]], expressed in units of 1/R.
    h = pulse_angle / duration
    frequency = np.hypot(eigenvalues, 2 * h)
    probability = (2 * h / frequency * np.sin(duration * frequency / 2)) ** 2
    chirality_by_level = np.diag(eigenvectors.conj().T @ chirality @ eigenvectors).real
    normalization = math.sin(pulse_angle) ** 2
    return {
        "mean_delivery_probability": float(np.mean(probability)),
        "intensity_over_resonant_probability": float(np.sum(probability) / normalization),
        "signed_over_resonant_probability": float(probability @ chirality_by_level / normalization),
    }


def sample(left_size, right_size, radius, duration, pulse_angle):
    left = [np.kron(j, np.eye(right_size)) for j in spin_matrices(left_size)]
    right = [np.kron(np.eye(left_size), j.T) for j in spin_matrices(right_size)]
    pauli_left = spin_dot(left)
    pauli_right = spin_dot(right)
    identity = np.eye(2 * left_size * right_size)
    gl = (2 * pauli_left + identity) / left_size
    gr = (2 * pauli_right - identity) / right_size
    dirac = math.sqrt(left_size * right_size) * (gl - gr) / 2
    yukawa = pauli_left - pauli_right
    assert np.max(np.abs(gr @ gr - identity)) < 1e-12
    assert np.max(np.abs(gl @ gl - identity)) < 1e-12
    assert np.max(np.abs(gr @ dirac + dirac @ gl)) < 1e-12

    jtotal = [np.kron(np.eye(2), a - b) + np.kron(sigma / 2, np.eye(left_size * right_size))
              for a, b, sigma in zip(left, right, PAULI)]
    degree = abs(left_size - right_size)
    square = sum(j @ j for j in jtotal) + (1 - degree ** 2) * identity / 4
    assert np.max(np.abs(dirac @ dirac - square)) < 1e-11
    energy, states = np.linalg.eigh(dirac)
    raw_energy, raw_states = np.linalg.eigh(yukawa)
    zero = np.abs(energy) < 1e-8
    index = round(float(np.trace((gl + gr) / 2).real))
    assert index == right_size - left_size
    assert np.count_nonzero(zero) == degree
    assert abs(np.trace(states[:, zero].conj().T @ gr @ states[:, zero]).real - index) < 1e-10
    assert abs(np.min(np.abs(raw_energy)) - degree / 2) < 1e-10
    times = {"common_24R": duration,
             "first_top_dark": 2 * math.sqrt(math.pi ** 2 - pulse_angle ** 2)
             / math.sqrt(left_size * right_size)}
    responses = {}
    for name, time in times.items():
        responses[name] = {
            "T_over_R": time,
            "GW": pulsed(energy, states, gr, time, pulse_angle),
            "linear_Yukawa": pulsed(raw_energy, raw_states, gr, time, pulse_angle),
        }
    assert abs(responses["first_top_dark"]["GW"]["signed_over_resonant_probability"] - index) < 1e-9
    gap = math.sqrt(degree + 1) / radius
    return {
        "index": index, "space_dimension": len(energy),
        "minimal_Yukawa_absolute_energy": float(np.min(np.abs(raw_energy))) / radius,
        "first_GW_gap": gap, "GW_levels": multiplets(energy),
        "linear_Yukawa_levels": multiplets(raw_energy), "pulses": responses,
    }


def calculated():
    radius, duration, angle = 1.25, 24, .28
    pairs = [(6, 4), (7, 3)]
    table = {}
    for large, small in pairs:
        orientation = [sample(large, small, radius, duration, angle),
                       sample(small, large, radius, duration, angle)]
        forward, backward = (s["pulses"]["common_24R"] for s in orientation)
        differences = {
            typ: (forward[typ]["signed_over_resonant_probability"]
                  - backward[typ]["signed_over_resonant_probability"]) / 2
            for typ in ("GW", "linear_Yukawa")
        }
        assert abs(differences["GW"] - (small - large)) < 1e-9
        table[f"{large}+{small}"] = {
            "large_from_small": orientation[0], "small_from_large": orientation[1],
            "half_difference_of_signed_24R_pulses": differences,
            "normalized_generator_charge_squared": 10 / (2 * small * large),
        }
    return {"conditions": {"g": .4, "mu": 2, "R": radius, "pulse_angle_hT": angle,
                           "common_T_over_R": duration},
            "samples": table, "two_block_abs_indices_SU10": [abs(10 - 2*n) for n in range(1, 6)],
            "extra_three_block_off_diagonal_absolute_indices": [3, 2, 1]}


def rounded(obj):
    if isinstance(obj, dict):
        return {key: rounded(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [rounded(v) for v in obj]
    if isinstance(obj, float):
        return 0.0 if abs(obj) < 1e-10 else float(f"{obj:.10g}")
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    data = rounded(calculated())
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != data:
            raise SystemExit("3538 independent results mismatch")
        print("3538 independent OK")
    else:
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
