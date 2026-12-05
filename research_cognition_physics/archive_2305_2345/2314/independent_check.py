"""Two inventory loops on the actual daughter, with a degenerate material triplet."""
import argparse
import hashlib
import json
from math import comb, factorial, sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def balanced(number):
    """Fock representation of R -> (R+W)/sqrt(2), W -> (W-R)/sqrt(2)."""
    matrix = np.zeros((number + 1, number + 1))
    for initial in range(number + 1):
        for final in range(number + 1):
            coeff = sum((-1)**(final-i)*comb(initial, i)*comb(number-initial, final-i)
                        for i in range(max(0, final + initial - number), min(final, initial) + 1))
            normalization = sqrt(factorial(final)*factorial(number-final) /
                                 (factorial(initial)*factorial(number-initial)))
            matrix[final, initial] = coeff*normalization*2**(-number/2)
    np.testing.assert_allclose(matrix.T @ matrix, np.eye(number + 1), atol=2e-13, rtol=0)
    return matrix


def inner(a, b):
    return np.trace(a.conj().T @ b)/3


def commutant_dimension(ops):
    eye = np.eye(3)
    equations = np.vstack([np.kron(eye, op)-np.kron(op.T, eye) for op in ops])
    return int(9 - np.linalg.matrix_rank(equations, tol=1e-10))


def analyze():
    old = json.loads((STAGE/"2310/results.json").read_bytes())
    tag, j, w, r, h = old["initial_measured_state"]
    levels = json.loads((STAGE/"../archive_2198_2240/2225/inputs.json").read_bytes())["matter_levels"]
    emission = levels["B_parent"] - levels["B_daughter"]
    assert (tag, j, w, r, h, emission) == (3, 1, 2, 14, 0, 8)
    n = w + r - emission
    initial = r - emission
    low, high = balanced(n), balanced(n + emission)
    first = low[:, initial]
    # Absorption and re-emission are actual pair inverses with reciprocal internal operator.
    for k in range(n+1):
        assert levels["B_parent"] + j*j + k + (n-k) + h == 24
        assert levels["B_daughter"] + j*j + k+emission + (n-k) + h == 24
    eye = np.eye(3, dtype=complex)
    shift = np.roll(eye, 1, axis=0)
    omega = np.exp(2j*np.pi/3)
    clock = np.diag([1, omega, omega**2])
    models = {"flat": (eye, eye), "commuting": (clock, clock.conj().T),
              "weyl": (shift, clock)}
    data = {}
    all_rates = {}
    for name, (op5, op7) in models.items():
        acts = [op5 if k == 5 else op7 if k == 7 else eye for k in range(n+1)]
        rates = []
        for angle in (0, np.pi/4, np.pi/2, np.pi):
            branch_amplitudes = first * np.exp(1j*np.arange(n+1)*angle)
            # Final mixer is the inverse; condition solely on its final photon number.
            rows = []
            for out in range(n + emission + 1):
                amplitude = sum(branch_amplitudes[k]*high[k+emission, out]*acts[k]
                                for k in range(n+1))
                rows.append(float(inner(amplitude, amplitude).real))
            assert abs(sum(rows)-1) < 1e-12
            rates.append(rows)
        all_rates[name] = rates
        commutator = (op7 @ op5).conj().T @ (op5 @ op7)
        trace = np.trace(commutator)/3
        data[name] = {
            "common_commutant_dimension_on_internal_fiber": commutant_dimension([op5, op7]),
            "quarter_turn_final_inventory_return": round(rates[2][r], 10),
            "order_overlap_real_imag": [round(float(trace.real), 10), round(float(trace.imag), 10)],
        }
    np.testing.assert_allclose(all_rates["weyl"], all_rates["commuting"], atol=1e-13)
    assert data["weyl"]["common_commutant_dimension_on_internal_fiber"] == 1
    assert data["commuting"]["common_commutant_dimension_on_internal_fiber"] == 3
    assert data["flat"]["common_commutant_dimension_on_internal_fiber"] == 9
    # Intermediate occupation readings disentangle all single-loop alternatives.
    paths = (first * high[emission:, r])**2
    result = {
        "round": 2314,
        "same_initial_tag_j_W_R_H": [tag, j, w, r, h],
        "branch": "conditioned on ready page, registered reciprocal gates, material triplet, and modes",
        "paid_energy": 24,
        "models": data,
        "intermediate_measured_final_return_all_three": round(float(sum(paths)), 10),
        "isolated_loop_5_and_7_conditional_probabilities": [round(float(paths[k]), 12) for k in (5, 7)],
        "two_filtered_loops_joint_probability_on_ready_material": round(float(paths[5]*paths[7]), 14),
        "old_ready_fraction_before_new_controls_or_triplet": old["ready_fraction_of_original_supply"],
        "experimental_measurement": False,
    }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    data = (json.dumps(analyze(), indent=2, allow_nan=False) + "\n").encode()
    target = HERE/"independent_results.json"
    if args.check:
        if target.read_bytes() != data:
            raise SystemExit("2314 independent replay mismatch")
    else:
        with target.open("xb") as handle:
            handle.write(data)
    print("2314 independent", hashlib.sha256(data).hexdigest()[:12])
