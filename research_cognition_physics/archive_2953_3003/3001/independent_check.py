"""Exact four-spin recovery and directed two-ring Ramsey test, calculated independently."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def swap(n, a, b):
    basis = np.arange(2**n).reshape((2,) * n)
    return np.eye(2**n)[basis.swapaxes(a, b).flatten()]


def singlet(n, a, b):
    return (np.eye(2**n) - swap(n, a, b)) / 2


def rotate(rho, gate):
    return gate @ rho @ gate.conj().T


def reduced(rho, sites):
    n = round(math.log2(rho.shape[0]))
    left = tuple(sites) + tuple(i for i in range(n) if i not in sites)
    dim = 2**len(sites)
    other = 2**n // dim
    grouped = rho.reshape((2,)*(2*n)).transpose(left + tuple(i+n for i in left))
    return np.trace(grouped.reshape(dim, other, dim, other), axis1=1, axis2=3)


def expect(rho, op):
    return float(np.trace(rho @ op).real)


def loaded_seam(site):
    # Signal doublet, A and B first, then a separate spectator-color block.
    st = singlet(3, 0, site)
    matrix = np.zeros((12, 12), dtype=complex)
    matrix[:8, :8] = st + 1j * (np.eye(8) - st)
    matrix[8:, 8:] = -1j * np.eye(4)
    return matrix


def words(ab, singlet_probability):
    ra, rb = loaded_seam(1), loaded_seam(2)
    density = np.kron(np.eye(3)/3, ab)
    same = np.trace(density @ rb @ ra)
    reverse = np.trace(density @ rb.conj().T @ ra)
    np.testing.assert_allclose(same, -2/3 + 1j*(1/6+singlet_probability/3), atol=2e-15)
    np.testing.assert_allclose(reverse, 5/6-singlet_probability/3, atol=2e-15)
    for power in range(-4, 5):
        z = np.trace(density @ np.linalg.matrix_power(ra, power))
        expected = ((1+3*(1j)**power)/2 + (-1j)**power) / 3
        np.testing.assert_allclose(z, expected, atol=2e-15)
    return {"forward_forward": [same.real, same.imag],
            "forward_reverse": [reverse.real, reverse.imag]}


def derive():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    # Sites A,W,B,R. R is a real stored old partner of B.
    identity = np.eye(16)
    aw, ab, br = singlet(4, 0, 1), singlet(4, 0, 2), singlet(4, 2, 3)
    swap_wb = swap(4, 1, 2)
    half = (identity + 1j * swap_wb) / math.sqrt(2)  # actual gate up to global phase
    inv = half.conj().T
    chirality = 1j * (swap_wb @ aw - aw @ swap_wb)
    np.testing.assert_allclose(np.linalg.norm(chirality, 2), math.sqrt(3)/2)
    result = {}
    for weight in cfg["boltzmann_factors_exp_betaJ"]:
        p = weight / (weight+3)
        initial = (p * aw + (1-p)*(identity-aw)/3) @ br
        plus, minus = rotate(initial, half), rotate(initial, inv)
        classical = (initial + rotate(initial, swap_wb))/2
        np.testing.assert_allclose(classical, (plus+minus)/2, atol=2e-15)
        for pair in itertools.combinations(range(4), 2):
            np.testing.assert_allclose(reduced(plus, pair), reduced(minus, pair), atol=2e-15)
        row = {}
        for label, rho, sign in (("positive", plus, 1), ("negative", minus, -1),
                                 ("classical_identity_or_swap", classical, 0)):
            after = rotate(rho, inv)
            sab = expect(rho, ab)
            np.testing.assert_allclose(expect(rho, chirality), sign*(p-0.25), atol=2e-15)
            np.testing.assert_allclose(expect(rho, br), 0.625, atol=2e-15)
            np.testing.assert_allclose(sab, (p+0.25)/2, atol=2e-15)
            np.testing.assert_allclose(expect(after, aw), (p+0.25+sign*(p-0.25))/2, atol=2e-15)
            np.testing.assert_allclose(expect(after, br), (1.25+0.75*sign)/2, atol=2e-15)
            if sign == 1:
                np.testing.assert_allclose(after, initial, atol=2e-15)
            row[label] = {
                "AB_singlet_before_inverse": sab, "BR_singlet_before_inverse": expect(rho, br),
                "three_spin_chirality": expect(rho, chirality), "AW_singlet_after_inverse": expect(after, aw),
                "BR_singlet_after_inverse": expect(after, br),
                "directed_two_ring_amplitudes_before_inverse": words(reduced(rho, (0,2)), sab)}
        result[str(weight)] = row
    c = cfg["contract"]
    # These new bounds require individually certified directed transport and path reference.
    new = {"coherent_seam_unitary_error_per_step": 0.0005,
           "coherent_tree_unitary_error_per_step": 0.0001, "reference_visibility_amplitude_error": 0.0002}
    ramsey_hw = (2*(c["source_singlet_probability_halfwidth"] + c["per_preparation_trace_distance_other"]
                    + c["exchange_pulse_angle_halfwidth"]) + 2*new["coherent_seam_unitary_error_per_step"]
                 + 4*new["coherent_tree_unitary_error_per_step"] + new["reference_visibility_amplitude_error"]
                 + 2*(c["other_readout_systematic_halfwidth"] + c["sampling_halfwidth"]))
    recovery_hw = (c["source_singlet_probability_halfwidth"] + c["per_preparation_trace_distance_other"]
                   + 2*c["exchange_pulse_angle_halfwidth"] + c["other_readout_systematic_halfwidth"]
                   + c["sampling_halfwidth"])
    gap = result["15"]["positive"]["directed_two_ring_amplitudes_before_inverse"]["forward_forward"][1] - 1/3
    assert gap > 2*ramsey_hw
    return {"data": result, "readout_requirements": new, "amplitude_halfwidth": ramsey_hw,
            "half_contact_15_gap_beyond_separability": gap, "recovery_singlet_halfwidth": recovery_hw,
            "chirality_operator_spectral_radius": math.sqrt(3)/2}


def flatten_round(obj):
    if isinstance(obj, dict):
        return {k: flatten_round(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [flatten_round(v) for v in obj]
    return round(float(obj), 11)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--write", action="store_true")
    modes.add_argument("--check", action="store_true")
    args = parser.parse_args()
    actual = flatten_round(derive())
    path = HERE / "independent_results.json"
    if args.write:
        path.write_text(json.dumps(actual, indent=2) + "\n", encoding="utf-8")
    else:
        if actual != json.loads(path.read_text(encoding="utf-8")):
            raise SystemExit("3001 independent stored results differ")
        print("3001 independent: four-spin recovery, chirality, directed witnesses and bounds verified")
