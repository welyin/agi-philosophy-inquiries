"""Independent reconstruction of ordered comparators and a nearby finite actuator obstruction."""

import argparse
from fractions import Fraction
from math import gcd
from pathlib import Path
import json
import numpy as np


def verify():
    ident = np.eye(2, dtype=complex)
    axes = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    s, r = Fraction(60, 61), Fraction(11, 61)
    assert s * s + r * r == 1
    order_rows = []
    gram_tables = []
    for sign in [1, -1]:
        a, b, c = [float(s) * ident + 1j * float(r) * axis * factor
                   for axis, factor in zip(axes, [1, 1, sign])]
        words = [ident, a, b, c]
        gram_tables.append(np.array([[np.trace(u.conj().T @ v).real / 2
                                      for v in words] for u in words]))
        predictions = [s**3 - sign * r**3, s**3 + sign * r**3]
        measured = []
        for compiled, prediction in zip([a @ b, b @ a], predictions):
            # Probability of the + idle-arm flag for a normalized Bell payload.
            p_plus = np.linalg.norm((compiled + c).reshape(-1) / np.sqrt(8))**2
            assert abs(p_plus - float((1 + prediction) / 2)) < 2e-14
            measured.append(str((1 + prediction) / 2))
        assert predictions[0] - predictions[1] == -2 * sign * r**3
        order_rows.append({"c_z_sign": sign, "ab_ba_plus_probabilities": measured})
    assert np.allclose(*gram_tables, rtol=0, atol=2e-14)
    actuators = []
    for prime in [7, 11, 31, 101]:
        pulse = Fraction(prime * prime - 1, prime * prime + 1)
        off = Fraction(2 * prime, prime * prime + 1)
        assert pulse**2 + off**2 == 1
        probability = 1 / (2 * (1 + pulse))
        assert probability == Fraction(prime * prime + 1, 4 * prime * prime)
        assert probability.denominator % prime == 0
        assert gcd(2 * (prime**2 + 1), prime) == 1
        actuators.append({"prime": prime, "source_overlap": str(pulse),
                          "required_probability": str(probability)})
    return {"round": 2695, "method": "matrix-interferometer plus independent denominator obstruction",
            "initial_gram_agrees": True, "ordered_flag_probabilities": order_rows,
            "nearby_finite_actuators": actuators}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).with_name("independent_results.json")
    report = verify()
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == report
    else:
        target.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("2695 independent checks passed")
