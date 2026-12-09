"""Independently compare two integer mechanical link assignments on one flux face."""
import argparse
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LEAF = np.array([0, 0, 1, 0, 0])
LEAF_AND_JUNCTION = np.array([0, 0, 1, 1, 0])


def hopping(flux):
    block = np.array([[1, 1, 1], [1, np.exp(1j * flux), 0]], dtype=complex)
    return np.block([[np.zeros((3, 3)), block.conj().T], [block, np.zeros((2, 2))]])


def middle(matrix):
    values, vectors = np.linalg.eigh(matrix)
    return values[2], vectors[:, 2]


def branch(hop, labels, recoil, k):
    return middle(hop + recoil * np.diag((k - labels) ** 2))


def spectrum(hop, labels, recoil):
    zero_energy, initial = branch(hop, labels, recoil, 0)
    one_energy, final = branch(hop, labels, recoil, 1)
    assert abs(zero_energy + one_energy - recoil) < 1e-12
    return one_energy - zero_energy, abs(np.vdot(final, initial)) ** 2


def neat(value):
    return round(float(value), 12)


def run():
    table = {}
    for r in (5, 11):
        flux = 2 * np.pi * 3 * r / 12
        hop = hopping(flux)
        baseline, zero = middle(hop)
        assert abs(baseline) < 1e-13
        # Their entire frozen light-state vectors agree point by point.
        for angle in (0, .31, 1.2, 3.8):
            wavefunctions = []
            for labels in (LEAF, LEAF_AND_JUNCTION):
                change = np.diag(np.exp(-1j * labels * angle))
                at_angle = change @ hop @ change.conj().T
                wavefunctions.append(change @ zero)
                assert np.linalg.norm(at_angle @ wavefunctions[-1]) < 1e-13
            assert np.linalg.norm(wavefunctions[0] - wavefunctions[1]) < 1e-13
        weak_values = []
        for labels in (LEAF, LEAF_AND_JUNCTION):
            value = np.vdot(zero, labels * zero).real
            variance = np.vdot(zero, labels ** 2 * zero).real - value ** 2
            assert np.allclose([value, variance], [.5, .25])
            inverse_action = np.linalg.pinv(hop, rcond=1e-10) @ ((labels - value) * zero)
            assert np.linalg.norm(inverse_action[:3]) < 1e-13
            third = np.vdot(inverse_action, (labels - value) * inverse_action).real
            weak_values.append(third)
        assert abs(weak_values[1] - weak_values[0] - .125) < 1e-13
        rows = {}
        for recoil in (.025, .05, .1, .2):
            first, first_weight = spectrum(hop, LEAF, recoil)
            second, second_weight = spectrum(hop, LEAF_AND_JUNCTION, recoil)
            rows[str(recoil)] = {
                "signed_line_A_in_J": neat(first), "signed_line_B_in_J": neat(second),
                "line_B_minus_A_in_J": neat(second - first),
                "line_difference_over_recoil_cubed": neat((second - first) / recoil ** 3),
                "unconditional_kick_weight_A": neat(first_weight),
                "unconditional_kick_weight_B": neat(second_weight),
                "difference_Hz_if_J_over_h_2500Hz": neat(2500 * (second - first)),
            }
        table[str(r)] = {
            "frozen_light_generator_mean_and_variance": [.5, .25],
            "cubic_E0_coefficients_A_B": [neat(v) for v in weak_values],
            "signed_lines": rows,
        }
    return {"round": 3188, "units": "energies in J; recoil = E_R/J", "cases": table}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    calculated = run()
    target = HERE / "independent_results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == calculated
        print("3188 independent OK: identical frozen light states, distinct mechanical spectra")
    else:
        target.write_text(json.dumps(calculated, indent=2) + "\n", encoding="utf-8")
