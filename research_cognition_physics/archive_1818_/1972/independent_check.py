"""Two correlated photons and a finite recoiler after the R1971 charged birth."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
X = I[::-1]
Z = np.diag([1, -1])
PLUS = np.ones(2) / math.sqrt(2)


def verify_birth():
    old = runpy.run_path(str(HERE.parent / "1971" / "check.py"))
    data = json.loads((HERE.parent / "1971" / "inputs.json").read_bytes())
    checked = old["calculate"](data)
    assert checked["whole_map_max_column_error"] < 1e-12
    assert checked["opposite_reference_difference"] < 1e-12
    # Construct every pump/candidate column from the two real absorption registers.
    first = runpy.run_path(str(HERE.parent / "1970" / "check.py"))
    pulse, emit = first["pulse"], first["emission"]
    analyser = old["analyse"](pulse)
    lookup = {}
    for r in (1, -1):
        for i, s in enumerate((1, -1)):
            for j, q in enumerate((1, -1)):
                excitation = -1j * np.array([r, q]) * emit(s, r)
                pump = (analyser @ np.r_[excitation, 0, 0])[2:]
                np.testing.assert_allclose(pump, I[:, i ^ j], atol=2e-13)
                lookup[i, j] = int(np.argmax(abs(pump)))
    return lookup


def expectation(state, operator):
    return float(np.trace(state @ operator).real)


def source_tests(lookup):
    encode = np.zeros((4, 4))
    for (i, j), k in lookup.items():
        encode[2*i+k, 2*i+j] = 1
    plus = np.outer(PLUS, PLUS)
    ideal = encode @ np.kron(plus, plus) @ encode.T
    early = encode @ np.kron(plus, I/2) @ encode.T
    zz = np.kron(I, Z)
    late = (ideal + zz @ ideal @ zz) / 2
    obs = [np.kron(X, I), np.kron(I, X), np.kron(X, X)]
    rows = {}
    for name, state, wanted in (("even", ideal, [1, 1, 1]),
                                ("incoherent_stock", early, [0, 0, 1]),
                                ("even_then_pump_dephased", late, [1, 0, 0])):
        values = [expectation(state, op) for op in obs]
        np.testing.assert_allclose(values, wanted, atol=2e-13)
        rows[name] = wanted
    return rows, encode


def check_all_input_operators(encode, v):
    # Each 4x4 matrix unit; other spectator/partner factors commute with all operations.
    for i in range(4):
        for j in range(4):
            rho = np.outer(np.eye(4)[i], np.eye(4)[j])
            joint = (encode @ rho @ encode.T).reshape(2, 2, 2, 2)
            corrected = np.zeros((2, 2))
            for sign in (1, -1):
                effect = (I + sign*v*X) / 2
                reduced = np.einsum("abcd,db->ac", joint, effect)
                unit = I if sign == 1 else Z
                corrected += unit @ reduced @ unit
            target = np.trace(rho.reshape(2, 2, 2, 2), axis1=1, axis2=3)
            np.testing.assert_allclose(corrected, target * np.array([[1, v], [v, 1]]),
                                       atol=2e-13)


def calculate():
    rows, encode = source_tests(verify_birth())
    # Uniform position grids on the ring cross-check that every two-coordinate marginal
    # is blind, but the translation-invariant three-coordinate moment is nonzero.
    t = 2 * np.pi * np.arange(19) / 19
    u, v, w = np.meshgrid(t, t, t, indexing="ij")
    phase = 2*(u+v-2*w)
    weight = 1 + np.cos(phase)
    for axis in range(3):
        np.testing.assert_allclose(weight.mean(axis=axis), 1., atol=2e-13)
    assert np.isclose(2*np.mean(weight*np.cos(phase)), 1.)
    max_recoil = math.sqrt(104) - 10
    records = {}
    blur = np.sinc(1/6)**2 * np.sinc(1/3)
    for name, angle in (("complete_phase_bins", math.pi/2),
                        ("sparse_symmetric_phase_bins", math.pi/6)):
        accepted = 2*angle/math.pi
        visibility = math.sin(angle)/angle
        check_all_input_operators(encode, visibility)
        check_all_input_operators(encode, visibility*blur)
        records[name] = {
            "acceptance_per_complete_registered_release": accepted,
            "conditional_Bell_fidelity": (1+visibility)/2,
            "incl_missed_unbiased_phase_on_miss": (1+accepted*visibility)/2,
            "conditional_Bell_same_with_each_position_noise_full_width_lambda_over_12":
                (1+visibility*blur)/2,
        }
    result = {"parent_X_pump_X_joint_XX": rows,
              "pump_and_recoiler_complete_joint_momentum_in_hbar_k": [0, 0],
              "recoiler_rest_energy_in_epsilon": 10.,
              "energy_additional_to_two_pump_quanta_in_epsilon": max_recoil,
              "photon_energy_if_no_extra_input_in_epsilon": 11/12,
              "blur_transfer": blur, "phase_records": records}
    return json.loads(json.dumps(result), parse_float=lambda x: round(float(x), 10))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    body = json.dumps(result, indent=2, sort_keys=True) + "\n"
    path = HERE / "independent_results.json"
    if args.check:
        if json.loads(path.read_bytes()) != result:
            raise SystemExit("Stored independent results differ")
    else:
        path.write_text(body, encoding="utf-8")
    print("1972 independent", hashlib.sha256(body.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
