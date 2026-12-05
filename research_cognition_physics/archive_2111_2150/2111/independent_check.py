"""Audit a signed, late orbital–store exchange on the original two-beat circuit."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0])
H = (I - 1j * Y) / np.sqrt(2)
VAC = np.array([[1], [0]], dtype=complex)
SINGLET = np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2)
SX = np.kron(X, I)
SY = np.kron(Y, I)
SZ = np.kron(Z, I)
RZ = np.kron(I, Z)
RX = np.kron(I, X)


def cnot(spin_controls):
    gate = np.zeros((4, 4))
    for spin, rail in itertools.product(range(2), repeat=2):
        targets = (spin, spin ^ rail) if spin_controls else (spin ^ rail, rail)
        gate[2 * targets[0] + targets[1], 2 * spin + rail] = 1
    return gate


WRITE = cnot(True)
RETURN = cnot(False)
ROTATE = np.kron(H, I)
BEAT = WRITE @ ROTATE @ RETURN
FIRST = BEAT @ np.kron(I, VAC)


def pulse(theta):
    return np.kron(I, np.cos(theta / 2) * I - 1j * np.sin(theta / 2) * X)


def arms(theta):
    mid = ROTATE @ RETURN @ pulse(theta) @ FIRST
    return mid, WRITE @ mid


def check_equal(lhs, rhs):
    np.testing.assert_allclose(lhs, rhs, atol=3e-14, rtol=0)


def expectation(state, operator):
    scalar = np.vdot(state, operator @ state)
    check_equal(scalar.imag, 0)
    return float(scalar.real)


def number(value):
    return round(float(value), 12) + 0.0


def lab_sector(gap):
    code = np.zeros((8, 4))
    for spin, rail in itertools.product(range(2), repeat=2):
        code[4 * spin + 2 * rail + (1 - rail), 2 * spin + rail] = 1
    energy = np.kron(I, np.diag([0, gap, gap, 2 * gap]))
    for gate in [WRITE, RETURN, ROTATE, pulse(np.pi / 2), pulse(-np.pi / 2)]:
        physical = code @ gate @ code.T + np.eye(8) - code @ code.T
        check_equal(physical.conj().T @ physical, np.eye(8))
        check_equal(energy @ physical, physical @ energy)
    check_equal(code.T @ energy @ code, gap * np.eye(4))


def evaluate():
    source = json.loads((HERE.parent / "../archive_2067_2110/2109" / "results.json").read_text(encoding="utf-8"))
    lab_sector(source["orbital_gap"])
    angles = [-np.pi, -np.pi / 2, -0.31, 0, 0.73, np.pi / 2, np.pi]
    for theta in angles:
        mid, final = arms(theta)
        check_equal(mid.conj().T @ SY @ mid, -np.sin(theta) * Z)
        check_equal(final.conj().T @ SY @ final, -np.sin(theta) * I)
        for y in [-1, 1]:
            bra = np.array([[1, -1j * y]]) / np.sqrt(2)
            observed = np.kron(bra, I) @ final
            weight = (np.cos(theta / 2) - y * np.sin(theta / 2)) / np.sqrt(2)
            transfer = (I - 1j * y * X) @ H / np.sqrt(2)
            check_equal(observed, weight * transfer)
            check_equal(transfer.conj().T @ observed, weight * I)
    rows = []
    pair_yy = np.kron(SY, SY)
    for q, r in itertools.product([-1, 1], repeat=2):
        a_mid, a_end = arms(q * np.pi / 2)
        b_mid, b_end = arms(r * np.pi / 2)
        mid = np.kron(a_mid, b_mid) @ SINGLET
        end = np.kron(a_end, b_end) @ SINGLET
        for axis in [SX, SY, SZ]:
            check_equal(expectation(mid, np.kron(axis, np.eye(4))), 0)
            check_equal(expectation(mid, np.kron(np.eye(4), axis)), 0)
        values = [
            expectation(mid, pair_yy),
            expectation(end, np.kron(SY, np.eye(4))),
            expectation(end, np.kron(np.eye(4), SY)),
            expectation(end, np.kron(RZ, RZ)),
            expectation(end, np.kron(RX, RX)),
        ]
        check_equal(values, [-q * r, -q, -r, -q * r, -1])
        rows.append({"q_A": q, "q_B": r, "mid_spin_YY": number(values[0]),
                     "end_spin_Y": [number(k) for k in values[1:3]],
                     "end_rail_ZZ": number(values[3]), "end_rail_XX": number(values[4])})
    # Classical which-exchange pages may even be perfectly correlated between sites.
    for theta, phi in itertools.product([0, np.pi], repeat=2):
        state = np.kron(arms(theta)[0], arms(phi)[0]) @ SINGLET
        check_equal(expectation(state, pair_yy), 0)
    worst_angle_errors = [0.12, 0.18]
    real_mid = np.kron(arms(np.pi / 2 + worst_angle_errors[0])[0],
                       arms(-np.pi / 2 - worst_angle_errors[1])[0]) @ SINGLET
    perfect_reader_score = (1 + expectation(real_mid, pair_yy)) / 2
    check_equal(perfect_reader_score, (1 + np.prod(np.cos(worst_angle_errors))) / 2)
    denominators = {}
    for stock, data in source["buffer_and_routing"].items():
        fixed, best = map(Fraction, (data["best_two_packet_service_with_1_to_6_messages"][0],
                                     data["two_high_ideal_retry"]))
        first = Fraction(data["two_high_first_split_attempt_only"])
        assert first == best / 2
        denominators[stock] = {
            label: {"ideal": str(rate), "no_return_ceiling": str(rate / 2)}
            for label, rate in [("fixed_pair_ideal_retry", fixed),
                                ("choose_pair_first_split_only", first),
                                ("choose_pair_ideal_retry", best)]
        }
    return {"angle_check_count": len(angles), "mid_singlet_and_late_return": rows,
            "same_population_dephased_pulse_mid_score": 0.5,
            "readout_example": {"angle_errors_rad": worst_angle_errors,
                                "ideal_detectors_score": number(perfect_reader_score),
                                "score_lower_with_each_detector_error_at_most_0.015":
                                    number(perfect_reader_score - 0.03)},
            "source_stock_denominators": denominators, "orbital_gap_J": source["orbital_gap"],
            "source_energy_by_word_J": {k: v["total"] for k, v in source["energy_by_word"].items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.dumps(evaluate(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    output = HERE / "independent_results.json"
    if args.check:
        if data != output.read_text(encoding="utf-8"):
            raise SystemExit("independent result mismatch")
    else:
        output.write_text(data, encoding="utf-8")
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])


if __name__ == "__main__":
    main()
