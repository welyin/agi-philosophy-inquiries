"""Two transported C children, one independently born neutral memory, and a joint echo."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
PLUS = np.array([1., 1.]) / np.sqrt(2)
BELL = np.eye(2).flatten() / np.sqrt(2)


def outer(vector):
    return np.outer(vector, vector.conjugate())


def turn(axis, angle):
    return np.cos(angle) * I + 1j * np.sin(angle) * axis


def check_equal(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-13)


def decimals(a):
    return np.round(np.maximum(np.asanyarray(a), 0), 12).tolist()


def old_tree():
    # Order: neutral token, continued C sibling, untouched C sibling.
    birth = np.zeros((8, 2))
    for bit in (0, 1):
        birth[4*(1-bit) + 2*bit + (1-bit), bit] = 1
    check_equal(birth.T @ birth, I)
    root = birth @ PLUS
    check_equal(root.reshape(2, 4) @ root.reshape(2, 4).T, I/2)
    return root


def round_trip(idle_sign, analyze, gamma):
    # D acts on the token, F on data and token. Three extra quarter turns undo idle.
    d = turn(X, -idle_sign*np.pi/4)
    f = (np.kron(I, I) + 1j*np.kron(Z, Z)) / np.sqrt(2)
    reset = np.linalg.matrix_power(d, 3)
    check_equal(reset @ d, -I)
    echo = np.kron(I, analyze @ reset) @ f.conj().T @ np.kron(I, d) @ f
    # Axes: business, its passive partner, token and both actual C siblings.
    state = np.kron(BELL, gamma).reshape(2, 2, 2, 4)
    final = np.einsum("bnij,ipjs->bpns", echo.reshape(2, 2, 2, 2), state)
    final = final.reshape(4, 8)
    check_equal(np.linalg.norm(final), 1)
    projections_data = (outer(BELL), np.eye(4)-outer(BELL))
    projections_tree = (outer(gamma), np.eye(8)-outer(gamma))
    cells = np.array([[np.linalg.norm(p @ final @ q.T)**2 for q in projections_tree]
                      for p in projections_data])
    reduced = final @ final.conj().T
    fazed = np.kron(Z, I) @ BELL
    check_equal(reduced, (outer(BELL)+outer(fazed))/2)
    check_equal(np.einsum("pnk,pmk->nm", final.reshape(4, 2, 4),
                           final.reshape(4, 2, 4).conj()), I/2)
    return cells


def evaluate():
    dictionary = json.loads((HERE.parent/"../archive_1893_1929/1915"/"inputs.json").read_text(encoding="utf8"))
    roles = dictionary["additional_matter_dictionary"]
    assert [roles[t]["charge_per_y_sign"] for t in ("N", "C")] == [0, 1]
    assert [roles[t]["pinned_energy"] for t in ("N", "C")] == [1, 3]
    rules = json.loads((HERE.parent/"../archive_1893_1929/1917"/"results.json").read_text(encoding="utf8"))
    candidates = rules["strongly_connected_ordered_rules"]
    assert len(candidates) == 9
    assert sorted(r["rule"] for r in candidates if r["slope_determinant"] == 0) == [
        [[0, 1], [0, 0]], [[1, 1], [1, 0]]]
    edge = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    assert edge["bank_rung"] == edge["edge_energy_coefficient"] == .5
    assert edge["total_field_plus_bank_in_half_rungs"] == edge["bank_top"] == 4
    meters = {}
    for s in (1, -1):
        flux = [0, s, 0, s, 0]  # the second child physically comes back first
        bank = [4 - e**2 for e in flux]
        assert all(0 <= j <= 4 for j in bank)
        meters[str(s)] = {"edge": flux, "bank": bank}
        actual = I.copy()
        for before, charge in zip(flux[:2], (s, -s)):
            local = turn(Z, charge*np.pi/4) if before == 0 else I
            actual = local @ actual
        check_equal(actual, turn(Z, s*np.pi/4))

    gamma = old_tree()
    analyzer = (I-1j*(X+Y+Z))/2
    check_equal(analyzer.conj().T @ analyzer, I)
    tables = {}
    for sign, expected in [(1, [[.25, .25], [0, .5]]),
                           (-1, [[0, .5], [.25, .25]])]:
        cells = round_trip(sign, analyzer, gamma)
        check_equal(cells, expected)
        check_equal(round_trip(sign, X @ analyzer @ X, gamma), expected)
        state = turn(X, -sign*np.pi/4) @ np.array([1., 0.])
        calibration = np.vdot(state, Y @ state).real
        check_equal(calibration, -sign)
        tables[str(sign)] = {"independent_neutral_Y": int(np.rint(calibration)),
                             "joint_pass_fail": decimals(cells),
                             "data_pass": float(np.round(cells[0].sum(), 12)),
                             "reference_pass": float(np.round(cells[:, 0].sum(), 12))}
    distance = np.abs(np.array(tables["1"]["joint_pass_fail"])
                      - np.array(tables["-1"]["joint_pass_fail"])).sum()/2
    return {"role_rules": len(candidates), "continuous_tables_up_to_renaming": 1,
            "logical_pinned_energy_both_C": 6, "reference_pinned_energy_CNC": 7,
            "edge_and_bank_by_first_charge": meters, "echo_by_precursor_sign": tables,
            "two_joint_laws_total_variation": float(distance),
            "equal_prior_success_from_joint_result": float((1+distance)/2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    data = json.dumps(evaluate(), indent=2, sort_keys=True) + "\n"
    destination = HERE/"independent_results.json"
    if checking:
        if destination.read_text(encoding="utf8") != data:
            raise SystemExit("independent results mismatch")
    else:
        destination.write_text(data, encoding="utf8")
    print(hashlib.sha256(data.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
