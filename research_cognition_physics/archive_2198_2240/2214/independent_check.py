"""Two binary spin analysers on qutrits. Check Table 5.4 and the unseen reversals."""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path

import numpy as np


# T. van Leent, doctoral thesis, Table 5.4. Axes X,Y,Z; parentheses in 0.001.
ROWS = {
    "6-": ((.779, .750, .846), (.030, .032, .025)),
    "6+": ((.816, .814, .848), (.027, .028, .024)),
    "11-": ((.753, .775, .783), (.030, .030, .031)),
    "11+": ((.805, .790, .736), (.027, .029, .032)),
    "23-": ((.774, .657, .654), (.030, .034, .036)),
    "23+": ((.740, .646, .638), (.030, .035, .037)),
    "33-": ((.666, .524, .504), (.038, .043, .045)),
    "33+": ((.590, .579, .590), (.042, .043, .043)),
}
PAULIS = [
    np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
]
LOGICAL = np.diag([1, 1, 0])
LEAK = np.diag([0, 0, 1])


def qutrit(operator):
    result = np.zeros((3, 3), dtype=complex)
    result[:2, :2] = operator
    return result


def expect(rho, effect):
    value = np.trace(rho @ effect)
    assert abs(value.imag) < 1e-11
    return value.real.item()


def bell_and_leak():
    x, y, z = ROWS["33-"][0]
    both = np.kron(LOGICAL, LOGICAL)
    layer = [qutrit(s) for s in PAULIS]
    products = [np.kron(s, s) for s in layer]
    bell = (both - sum(products)) / 4
    rho_code = (both - sum(e * op for e, op in zip((x, y, z), products))) / 4
    alice = (LOGICAL - sum(e * op for e, op in zip((x, y, z), layer))) / 2
    rho_leak = np.kron(alice, LEAK)
    result = {}
    for name, rho in [("both_logical", rho_code), ("bob_in_m0", rho_leak)]:
        assert np.linalg.eigvalsh(rho)[0] > -1e-12 and np.isclose(np.trace(rho), 1)
        readouts, t, margins = [], [], []
        for op in layer:
            margins.append(expect(rho, np.kron(np.eye(3), op + LEAK)))
            correlations = [expect(rho, np.kron(a * op + LEAK, b * op + LEAK))
                            for a, b in [(1, 1), (-1, 1), (1, -1), (-1, -1)]]
            pp, mp, pm, mm = correlations
            t.append((pp - mp - pm + mm) / 4)
            readouts.append([(v + 1) / 2 for v in correlations])
        score = (1 - sum(t)) / 4
        np.testing.assert_allclose(np.asarray(readouts)[:, 0] - np.asarray(readouts)[:, 1],
                                   [-x, -y, -z], atol=1e-12)
        result[name] = {"p_equal_by_axis_pp_mp_pm_mm": readouts, "double_reversal": t,
                        "bob_three_existing_unflipped_margins": margins,
                        "both_in_code": expect(rho, both), "singlet_weight": expect(rho, bell),
                        "repaired_channel_entanglement_fidelity": score,
                        "pauli_channel_half_diamond_to_ideal": 1 - score}
    np.testing.assert_allclose(np.array(result["both_logical"]["p_equal_by_axis_pp_mp_pm_mm"])[:, :2],
                               np.array(result["bob_in_m0"]["p_equal_by_axis_pp_mp_pm_mm"])[:, :2])
    return result


def bounds(contrasts):
    total = sum(contrasts)
    f = max(0, (total - sqrt(3)) / (3 - sqrt(3)))
    b_max = min(1, (3 - total) / (3 - sqrt(3)))
    repaired = max(0, (1 + total - sqrt(3) * b_max) / 4)
    return {"T": total, "physical_bell_lower": f, "repaired_fidelity_lower": repaired,
            "contrast_norm": sqrt(sum(v * v for v in contrasts))}


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v) for v in value]
    if isinstance(value, float):
        return 0.0 if abs(value) < 1e-11 else float(format(value, ".10g"))
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rows = {name: {"printed": x, "one_widths": dx, "center": bounds(x),
                   "all_three_down_one_printed_width": bounds([a - b for a, b in zip(x, dx)])}
            for name, (x, dx) in ROWS.items()}
    model = {str(dist): (1 + 8 * sum(sum(ROWS[f"{dist}{s}"][0]) for s in "-+") / 6) / 9
             for dist in [6, 11, 23, 33]}
    total = sum(ROWS["33-"][0])
    leak_threshold = (total - 1) / sqrt(3)
    chance_if_zero_margins = (1 + total - sqrt(3) / (1 + sqrt(3))) / 4
    holdout = {"strict_upper_on_bob_leak_for_fidelity_above_half": leak_threshold,
               "sufficient_bob_margin_norm_below": (1 + sqrt(3)) * leak_threshold - 1,
               "conditional_lower_if_all_bob_margins_zero": chance_if_zero_margins}
    result = json.dumps(rounded({"rows": rows, "white_noise_average_from_rounded_centers": model,
                                 "existing_margins_holdout_33km_minus": holdout,
                                 "constructed_33km_minus_examples": bell_and_leak()}),
                        indent=2, sort_keys=True) + "\n"
    file = Path(__file__).with_name("independent_results.json")
    if args.check:
        if file.read_text(encoding="utf-8") != result:
            raise SystemExit("Independent check failed")
    else:
        file.write_text(result, encoding="utf-8")
    print("2214 independent", hashlib.sha256(result.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
