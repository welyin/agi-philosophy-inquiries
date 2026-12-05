"""Recover the unknown one-excitation heat input of the actual 1956 contact."""
import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SINGLE = [2, 1]  # explicitly ordered as 10, 01


def close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-12, rtol=0)


def load(rel):
    return json.loads((HERE / rel).read_bytes())


def pure(vec):
    return np.outer(vec, np.conj(vec))


def rounded(x):
    return round(float(x), 11) or 0.0


def compute():
    base = runpy.run_path(str(HERE / "../1956/check.py"))
    gate = base["full_route"](runpy.run_path(str(HERE / "../1935/check.py")))
    data = load("../1935/inputs.json")
    a, b = data["probability_excited_A"], data["probability_excited_B"]
    clock = load("../1938/results.json")["clock_K"]
    angle = math.pi / 6
    chi = np.array([-1j*math.sin(angle), math.cos(angle)])
    phase_gate = [np.diag([1, -1j]), np.diag([-1j, 1])]
    k, x = abs(chi[0]*chi[1]), abs(chi[1])**2
    amp = np.kron(chi[:, None], np.eye(4)[:, SINGLE])
    instrument = (gate @ amp).reshape(2, 4, 2)
    for j, h in enumerate(SINGLE):
        close(instrument[:, h, :], chi[j]*phase_gate[j])
    close(instrument[:, [0, 3], :], 0)
    # Recover the complete channel, off-diagonal matrix units included.
    for elementary in np.eye(4).reshape(4, 2, 2):
        restored = np.zeros((2, 2), complex)
        for j, h in enumerate(SINGLE):
            kraus = phase_gate[j].conj().T @ instrument[:, h, :]
            restored += kraus @ elementary @ kraus.conj().T
        close(restored, elementary)

    def outputs(c, z):
        q, r = a-c, b-c
        heat = np.diag([1-a-b+c, r, q, c]).astype(complex)
        heat[1, 2], heat[2, 1] = z, np.conj(z)
        joint = gate @ np.kron(pure(chi), heat) @ gate.conj().T
        split = joint.reshape(2, 4, 2, 4)
        logic = np.trace(split, axis1=1, axis2=3)
        end = np.trace(split, axis1=0, axis2=2)
        current = x*q-(1-x)*r
        close(np.diag(end), [heat[0, 0], r+current, q-current, c])
        close(end[1, 2], -1j*(q-r)*chi[1]*chi[0].conj())
        close(logic[0, 1], (1-a-b+2*c)*chi[0]*chi[1].conj()+1j*(1-2*x)*np.conj(z))
        code = np.eye(4)[:, [3, 0]]  # the two physical copies use y=1-ell
        encoded = code @ logic @ code.T
        partial = encoded.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
        negativity = -sum(min(0., v) for v in np.linalg.eigvalsh(partial))
        close(negativity, abs(logic[0, 1]))
        return end, negativity

    c = a*b
    q, r = a-c, b-c
    total = q+r
    eff = x*q-(1-x)*r
    plus, plus_n = outputs(c, math.sqrt(q*r))
    minus, minus_n = outputs(c, -math.sqrt(q*r))
    close(plus, minus)
    lo_c, hi_c = 0., (a+b)/2-math.sqrt(1.5)*(a-b)/2
    lo = outputs(lo_c, -math.sqrt(a*b))[1]
    hi = outputs(hi_c, math.sqrt((a-hi_c)*(b-hi_c)))[1]
    close(lo, k*(1-a-b)-0.5*math.sqrt(a*b))
    close(hi, k-(a-b)/(2*math.sqrt(2)))
    # Charged endpoints and neutral partner, with correct 6:5 single-sector input.
    ref = np.array([math.sqrt(q/total), 0, 0, math.sqrt(r/total)])
    blind = np.zeros((4, 4), complex)
    for h in SINGLE:
        branch = np.kron(phase_gate[1].conj().T @ instrument[:, h, :], np.eye(2)) @ ref
        blind += pure(branch)
    fidelity = np.vdot(ref, blind @ ref).real
    close(fidelity, 1-4*(1-x)*q*r/total**2)
    return dict(
        input_coherent_phase_y_equals_one_minus_ell=True,
        matrices_verified="All four one-excitation matrix units, using the complete old RF route",
        single_sector_probability=rounded(total),
        accepted_end_10_probability_per_raw=rounded((1-x)*total),
        accepted_end_01_probability_per_raw=rounded(x*total),
        B_gain_per_raw_in_lower_gap_units=rounded(eff),
        B_gain_per_raw_in_upper_local_lower_gap_units=rounded(eff/clock),
        heat_only_coherence_re_01_10=rounded(plus[1, 2].real),
        merged_heat_phase_fringe_diff_per_raw=rounded(2*plus[1, 2].real),
        negativity_equal_calorimetry_opposite_z=[rounded(plus_n), rounded(minus_n)],
        all_marginal_compatible_negativity_range=[rounded(lo), rounded(hi)],
        probabilities_11_at_range_endpoints=[rounded(lo_c), rounded(hi_c)],
        best_universal_half_diamond_error_no_end_flag=rounded(1-x),
        partner_verification_conditional_probability_no_end_flag=rounded(fidelity),
        partner_verification_conditional_probability_exact_end_flag=1.0,
        raw_partner_acceptance_gap=rounded(total*(1-fidelity)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    wire = (json.dumps(compute(), indent=2)+"\n").encode()
    out = HERE / "independent_results.json"
    if args.check:
        assert wire == out.read_bytes(), "independent results differ"
    else:
        out.write_bytes(wire)
    print("1960 independent verified", hashlib.sha256(wire).hexdigest()[:12])
