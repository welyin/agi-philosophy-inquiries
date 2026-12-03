"""Two passes on the same AB material. Exact integer contractions, then full-channel checks."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def bell_test(real, imag, pairs):
    """Unnormalised six-particle ket in order R A B C1 C2 S, squared norm 864."""
    labels = list("rabcds")
    for one, other in pairs:
        labels[labels.index(other)] = one
    rest = "".join(s for s in labels if labels.count(s) == 1)
    expr = "".join(labels) + "->" + rest
    xr, xi = (np.einsum(expr, x) for x in (real, imag))
    return Fraction(int((xr * xr + xi * xi).sum()), 864 * 3**len(pairs))


def trace_legs(matrix, keep):
    tags = list(range(3))
    data = matrix.reshape((3,) * 6)
    for leg in sorted(set(tags) - set(keep), reverse=True):
        pos = tags.index(leg)
        data = np.trace(data, axis1=pos, axis2=pos + len(tags))
        tags.pop(pos)
    return data.reshape(3**len(keep), 3**len(keep))


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_bytes())
    assert cfg["dimension"] == 3
    eye = np.eye(3, dtype=np.int64)
    col = eye.reshape(9, 1)
    ell, rmap = np.kron(eye, col), np.kron(col, eye)
    even = (ell + rmap) @ (ell + rmap).T
    odd = (ell - rmap) @ (ell - rmap).T
    pulse_real = 4 * np.eye(27, dtype=np.int64) - even - odd
    Hneg = (ell @ ell.T + rmap @ rmap.T) / 3
    levels, vectors = np.linalg.eigh(Hneg)
    bell = col @ col.T / 3
    rows = {}
    for key in cfg["protocols"]:
        a, b = [1 if char == "+" else -1 for char in key]
        imag_pulse = b * odd
        pulse = (pulse_real + 1j * imag_pulse) / 4
        time = np.pi * float(Fraction(cfg["duration_in_units_of_hbar_over_g"][
            "forward_pi_multiple" if b == 1 else "other_pi_multiple"]))
        exact_h_evolution = (vectors * np.exp(1j * time * levels)) @ vectors.conj().T
        assert np.linalg.norm(pulse - exact_h_evolution, 2) < 2e-14
        # The first pulse on the supplied template, including its common phase.
        first_clock = np.pi * float(Fraction(cfg["duration_in_units_of_hbar_over_g"][
            "forward_pi_multiple" if a == 1 else "other_pi_multiple"]))
        first_exact = (vectors * np.exp(1j * first_clock * levels)) @ vectors.conj().T @ (ell / np.sqrt(3))
        v = (ell + 1j * a * rmap) / np.sqrt(6)
        phase = np.vdot(v, first_exact) / 3
        assert abs(abs(phase) - 1) < 2e-14 and np.linalg.norm(first_exact - phase * v, 2) < 2e-14
        first_r = np.einsum("rabc,ds->rabcds", ell.T.reshape((3,) * 4), eye)
        first_i = a * np.einsum("rabc,ds->rabcds", rmap.T.reshape((3,) * 4), eye)

        def forward(mat, data):
            return np.einsum("ijkabd,rabcds->rijcks", mat.reshape((3,) * 6), data)

        xr = forward(pulse_real, first_r) - forward(imag_pulse, first_i)
        xi = forward(pulse_real, first_i) + forward(imag_pulse, first_r)
        assert bell_test(xr, xi, []) == 1
        tests = {"RC1": [("r", "c")], "AS": [("a", "s")], "RC2": [("r", "d")],
                 "RC1_and_AS": [("r", "c"), ("a", "s")], "RC2_and_AS": [("r", "d"), ("a", "s")]}
        scores = {name: bell_test(xr, xi, pairs) for name, pairs in tests.items()}
        assert [scores[t] for t in cfg["primary_readouts"][:2]] == [Fraction(5, 9), Fraction(13, 36)]
        assert scores["RC1_and_AS"] == Fraction(25, 81)
        align = a == b
        assert scores["RC2"] == (Fraction(1, 4) if align else Fraction(1, 36))
        assert scores["RC2_and_AS"] == (Fraction(1, 9) if align else Fraction(1, 81))
        coeff = Fraction(1 + 4 * a * b, 32)
        for i, j in np.ndindex(3, 3):
            unit = np.outer(eye[i], eye[j])
            mem = trace_legs(v @ unit @ v.conj().T, [0, 1])
            op = np.kron(unit, eye)
            expected = (op / 3 + np.trace(unit) * bell + 1j * a * (bell @ op - op @ bell)) / 2
            assert np.max(np.abs(mem - expected)) < 2e-14
            spent = pulse @ np.kron(mem, eye / 3) @ pulse.conj().T
            x = float(coeff)
            assert np.max(np.abs(trace_legs(spent, [2]) - x*unit - (1-x)*np.trace(unit)*eye/3)) < 2e-14
        scores["four_basis_cross_payment"] = (1 + 3 * scores["RC2"]) / 4
        scores["old_input_to_new_probe_depolarizing_coefficient"] = coeff
        rows[key] = {k: str(val) for k, val in scores.items()}
    error = Fraction(cfg["benchmark_per_run_trace_distance_budget"])
    accepted = Fraction(cfg["required_orientation_probability_per_tree"])**3
    return {"ordered_pulse_checks": rows, "accepted_three_samples_from_ready_root": str(accepted),
            "blank_count_for_fixed_three_tree_supply": 5*2+15*3,
            "full_denominator_cross_payment_contrast_before_other_losses": str(accepted / 6),
            "averaged_first_history_cross_singlet": "5/36",
            "AB_projector_prob_after_first": "5/9", "BC2_projector_prob_before_second": "1/9",
            "minimum_singlet_contrast_under_registered_error": str(Fraction(2, 9)-2*error),
            "minimum_second_direct_witness_above_separable": str(Fraction(1, 36)-error)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = calculate()
    target = HERE / "results.json"
    if args.check:
        assert out == json.loads(target.read_bytes())
    else:
        target.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()[:12])
