"""Charged-pair preparation, common-edge spectral phase, and heralded direction readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def generators():
    out = []
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for val in (1., -1j):
            matrix = np.zeros((3, 3), complex)
            matrix[i, j], matrix[j, i] = val, np.conjugate(val)
            out.append(matrix / 2)
    out += [np.diag([1., -1., 0.])/2, np.diag([1., 1., -2.])/(2*np.sqrt(3))]
    return out


def character_time(conjugated, exposure):
    eye = np.eye(3)
    casimir = np.zeros((9, 9), complex)
    for T in generators():
        right = -T.conj() if conjugated else T
        gen = np.kron(T, eye) + np.kron(eye, right)
        casimir += gen @ gen
    values = np.linalg.eigvalsh(casimir) / (4/3)
    expected = [0.] + [2.25]*8 if conjugated else [1.]*3 + [2.5]*6
    np.testing.assert_allclose(values, expected, atol=1e-13)
    return np.mean(np.exp(-1j*exposure*values))


def rank(cut):
    total = 0
    for p in range(cut + 1):
        for q in range(cut - p + 1):
            dim = (p + 1) * (q + 1) * (p + q + 2) // 2
            total += dim * dim
    return total


def route_rank(words):
    total = {(0, 0)}
    for word in words:
        current = {(0, 0)}
        for sense in word:
            following = set()
            for p, q in current:
                if sense > 0:
                    choices = [(p + 1, q), (p - 1, q + 1), (p, q - 1)]
                else:
                    choices = [(p, q + 1), (p + 1, q - 1), (p - 1, q)]
                following.update((a, b) for a, b in choices if min(a, b) >= 0)
            current = following
            total.update(current)
    return sum(((p + 1) * (q + 1) * (p + q + 2) // 2)**2 for p, q in total)


def number(value):
    return round(float(value), 12)


def calculate():
    exposure = 4 * np.pi / 3
    phi = np.array([character_time(False, exposure), character_time(True, exposure)])
    np.testing.assert_allclose(phi, [(-1+1j*np.sqrt(3))/2, -7/9], atol=1e-12)
    # Each successful driven loop applies Tr U / 3. Two loads and two inverse
    # loads, followed by an independent joint seven-link vacuum test.
    prep_probability = 1/81
    kraus = prep_probability * np.diag(phi)
    vector = kraus @ (np.ones(2) / np.sqrt(2))
    success = np.vdot(vector, vector).real
    cross = 2 * vector[0].conj() * vector[1] / success
    z = (abs(vector[0])**2 - abs(vector[1])**2) / success
    np.testing.assert_allclose([cross.real, cross.imag, z],
                               [63/130, 63*np.sqrt(3)/130, 16/65])
    np.testing.assert_allclose(abs(cross)**2 + z*z, 1.)
    amplitude = abs(np.diag(kraus))
    unfiltered_f = np.sum(amplitude)**2 / (2 * np.sum(amplitude**2))
    filtered_success = np.min(amplitude)**2
    undo = np.diag(np.sqrt(filtered_success) / np.diag(kraus))
    np.testing.assert_allclose(undo @ kraus, np.sqrt(filtered_success)*np.eye(2), atol=1e-13)
    np.testing.assert_allclose(np.linalg.norm(undo, 2), 1.)
    # Two separate bounded +/-1 measurements, joint failure <=5% for the means,
    # conditional on the target accepted sample count in each basis.
    tol = .1
    per_basis_n = math.ceil(2 * math.log(2/.025) / tol**2)
    opposite = np.array([character_time(False, -exposure), character_time(True, -exposure)])
    np.testing.assert_allclose(opposite, phi.conj())
    return {"round":2339, "direction_phases_real_imag":[[number(k.real),number(k.imag)] for k in phi],
        "two_singlet_load_joint_probability":number(prep_probability),
        "direction_specific_total_event_from_unloaded_vacuum":[number(k) for k in amplitude**2],
        "balanced_total_seven_vacuum_and_all_flags":number(success),
        "conditioned_direction_Bloch":list(map(number, [cross.real, cross.imag, z])),
        "phase_corrected_unfiltered_conditioned_Bell":number(unfiltered_f),
        "phase_corrected_unfiltered_worst_input_conditioned_fidelity":number(4*np.prod(amplitude)/np.sum(amplitude)**2),
        "exact_unknown_return_success_per_initial_attempt":number(filtered_success),
        "retained_regular_rep_dimension_per_shared_outer_edge":[rank(4),rank(2)],
        "route_specific_sufficient_dimensions_per_shared_outer_edge":[
            route_rank([(1,1,-1,-1),(1,-1,1,-1)]), route_rank([(1,-1),(-1,1)])],
        "illustrative_accepted_shots_per_X_or_Y_basis_at_tolerance_0_1":per_basis_n,
        "mean_raw_trials_per_basis_ideal_at_that_yield":number(per_basis_n/success),
        "empirical_observations":0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2, allow_nan=False) + "\n").encode("utf8")
    target = HERE / "independent_results.json"
    if args.check:
        if data != target.read_bytes():
            raise SystemExit("2339 independent replay mismatch")
    else:
        with target.open("xb") as file:
            file.write(data)
    print("2339 independent", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
