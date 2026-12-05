"""Independent two-event clock checks using conditional quantum states, including drift."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np


X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
I = np.eye(2)
BELL = np.array([0, 1, 1, 0], dtype=complex) / math.sqrt(2)


def advance(phase):
    return np.diag(np.exp(0.5j * phase * np.array([-1, 1])))


def joint_table(phase_a, phase_b, observable):
    """Apply A's operation first, then measure B after its full free phase."""
    psi = np.kron(advance(phase_a), I) @ BELL
    table = []
    for first in (1, -1):
        after_a = np.kron((I + first * X) / 2, I) @ psi
        second_site = np.kron(I, advance(phase_b)) @ after_a
        for second in (1, -1):
            branch = np.kron(I, (I + second * observable) / 2) @ second_site
            table.append(np.vdot(branch, branch).real)
    return np.array(table)


def clock_readout():
    samples = 0
    for first_phase in (0.0, 0.219, 3.94, 13.1):
        for lag in (-0.92, 0.0, 0.512, 2.71, 5.99, 11.13):
            for observable, quadrature in ((X, math.cos), (Y, math.sin)):
                p = joint_table(first_phase, first_phase + lag, observable)
                signed = np.array([1, -1, -1, 1])
                assert np.allclose(p, (1 + signed * quadrature(lag)) / 4, atol=1e-13)
                assert np.allclose(joint_table(first_phase, first_phase + lag + 2*math.pi,
                                               observable), p, atol=1e-13)
                samples += 1
    return samples


def drift_pair():
    storage = Fraction(10)
    detuning = Fraction(1, 100)
    duration = Fraction(3, 5)
    other = duration + 2 * detuning * storage
    actual = []
    for rate, elapsed in ((1 - detuning, duration), (1 + detuning, other)):
        phase_a = rate * storage
        phase_b = storage + elapsed
        actual.append((phase_a, phase_b))
    assert actual[0][1]-actual[0][0] == actual[1][1]-actual[1][0]
    for obs in (X, Y):
        rows = [joint_table(float(a), float(b), obs) for a, b in actual]
        assert np.allclose(rows[0], rows[1], atol=1e-13)
    return {"storage_at_issue": str(storage), "max_frequency_error": str(detuning),
            "candidate_durations": [str(duration), str(other)],
            "shared_relative_phase": str(actual[0][1] - actual[0][0]),
            "minimax_absolute_error_lower": str((other-duration)/2)}



def ensemble_ambiguity():
    base = 0.17
    h = math.pi/3
    left = [(2,h),(1,3*h)]
    right = [(1,0),(2,2*h)]
    for obs in (X, Y):
        def mixed(islands):
            return sum(w*joint_table(0,base+t,obs)/3 for w,t in islands)
        assert np.allclose(mixed(left),mixed(right),atol=1e-13)
    assert np.isclose(sum(w*t for w,t in left)/3-sum(w*t for w,t in right)/3,h/3)
    return {"phase_offset":base,"window_width":"pi","distinct_mean_phase_gap":"pi/9",
            "one_pair_per_independent_delivery":True}

def required_pairs():
    eta = Fraction(1, 20)
    threshold = 4 * eta * (1 - eta)
    squared_overlap = Fraction(3, 4)  # For a phase gap pi/3.
    count = 1
    while squared_overlap**count > threshold:
        count += 1
    assert count == 6
    # Independently check the optimal conditional two-hypothesis quantum distance.
    phase = math.pi / 3
    for n in (1, 2, 3):
        u = np.array([1, 1], dtype=complex) / math.sqrt(2)
        v = advance(phase) @ u
        a = b = np.ones(1)
        for _ in range(n):
            a, b = np.kron(a, u), np.kron(b, v)
        delta = np.outer(a, a.conj()) - np.outer(b, b.conj())
        direct = np.sum(np.abs(np.linalg.eigvalsh(delta))) / 2
        assert np.isclose(direct, math.sqrt(1 - float(squared_overlap**n)))
    return {"phase_gap": "pi/3", "maximum_error_each": str(eta),
            "necessary_clock_pairs": count}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = {"round": 2724, "chronological_joint_tables": clock_readout(),
              "mixture_ambiguity": ensemble_ambiguity(),
              "indistinguishable_detunings": drift_pair(),
              "finite_resolution_necessary_resources": required_pairs()}
    raw = (json.dumps(result, indent=2) + "\n").encode("utf8")
    path = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert path.read_bytes() == raw
    else:
        path.write_bytes(raw)
    print("2724 independent verified", hashlib.sha256(raw).hexdigest()[:12])


if __name__ == "__main__":
    main()
