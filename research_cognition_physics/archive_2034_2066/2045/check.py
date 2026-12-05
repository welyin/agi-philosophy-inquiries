"""Follow the unmeasured, energy-bearing output into a second surveyed shell."""

import argparse
import hashlib
import itertools
import json
import math
import runpy
from fractions import Fraction as F
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)


def shell_after_feed(gates, sign):
    initial = np.diag([.25]*2 + [.1]*5)
    words = list(itertools.product((0, 1), repeat=3))
    fuel = np.diag([2**sum(w)*5**(3-sum(w))/343 for w in words]).astype(complex)
    for i, j, relative in [(2, 1, 1), (6, 5, -1)]:
        fuel[i,j] = relative * sign * 20j/343
        fuel[j,i] = fuel[i,j].conjugate()
    assert min(np.linalg.eigvalsh(fuel)) > -1e-14
    out = np.zeros_like(initial, dtype=complex)
    for i, j in zip(*np.nonzero(fuel)):
        block = initial
        for gate, x, y in zip(gates, words[i], words[j]):
            block = sum(gate[:,r,:,x] @ block @ gate[:,r,:,y].conj().T for r in (0,1))
        out += fuel[i,j] * block
    close(np.trace(out), 1)
    close(np.trace(out[2:,2:]), .5)
    return out


def joint_readout(source, analyser, phase, receiver):
    cold = np.diag([1, 0])
    after = analyser @ np.kron(phase @ source @ phase.conj().T, cold) @ analyser.conj().T
    ready = np.diag([.5, .5] + [0]*5)
    # Source, receiver, cell. The cell has not been measured or discarded.
    start = np.kron(after, ready).reshape(7,2,7,7,2,7).transpose(0,2,1,3,5,4).reshape(98,98)
    evolution = np.kron(np.eye(7), receiver)
    end = evolution @ start @ evolution.conj().T
    probs = end.diagonal().real.reshape(7,7,2)
    close(probs[:,:,1], 0)
    sectors = (slice(0,2), slice(2,7))
    return np.array([[probs[i,j,:].sum() for j in sectors] for i in sectors])


def rounded(x):
    return round(float(x), 10)


def calculate():
    src = json.loads((HERE / SPEC["source_numbers"]).read_text(encoding="utf-8"))
    assert F(src["imag_pair_phase_reader_difference"]) == F(5,98)
    old = runpy.run_path(str(HERE / SPEC["stock_contacts"]))
    root = (HERE / SPEC["stock_contacts"]).parent
    singlets = runpy.run_path(str(root / old["INPUTS"]["previous_boundary_code"]))
    embeddings = old["embed_pairs"](singlets)

    def gate(i):
        return old["contact"](embeddings[i,SPEC["common_leg"]], math.pi/2)

    gates = [gate(i).reshape(7,2,7,2) for i in SPEC["source_routes_zero_based"]]
    phase = np.eye(7, dtype=complex)
    v = embeddings[SPEC["phase_address"],SPEC["common_leg"]]
    phase[2:,2:] += (1j-1) * v @ v.conj().T
    survey = runpy.run_path(str(HERE / SPEC["mechanics"]))
    S, faces, six, _, _ = survey["reconstruction"](np.array(survey["SPEC"]["survey_vertices"], float))
    gains = np.asarray(six)-S
    close(gains, S-2*faces)
    close(np.mean(gains), S/2)
    eps_face = survey["run"]()["error_per_triangle_for_frozen_shape"]
    eps_face = math.ceil(eps_face * 1e9) / 1e9
    cases = {}
    for name, sign in (("positive_imaginary",1), ("negative_imaginary",-1)):
        rho = shell_after_feed(gates, sign)
        analyser = gate(SPEC["analyser_address"])
        receiver = gate(SPEC["receiver_address"])
        out = joint_readout(rho, analyser, phase, receiver)
        p = F(1,5)-sign*F(5,196)
        expected = [[.5,float(p)], [.5-float(p),0]]
        close(out, expected)
        blank = joint_readout(rho, analyser, np.eye(7), receiver)
        close(blank, [[.5,.2],[.3,0]])
        pnum = float(p)
        cases[name] = {
            "received_gap_probability": str(p),
            "joint_source_receiver_00_01_10_11": [rounded(x) for x in out.flat],
            "matched_replacement_11": rounded(pnum*(.5-pnum)),
            "receiver_internal_gain_in_e": rounded(pnum*SPEC["gap_in_original_e"]),
            "absolute_receiver_mean_area": rounded(S*(1+pnum/2)),
            "mean_area_by_fixed_seam": [rounded(S+pnum*x) for x in gains],
        }
    dp = F(5,98)
    ep = SPEC["per_group_probability_drift_budget"]
    tv = SPEC["seam_TV_given_activated_budget"]
    error = S*ep + (.4+2*ep)*tv*np.ptp(gains) + 12*eps_face
    sampling = 2*math.sqrt(math.log(4/SPEC["failure_probability_for_joint_sampling_bound"])
                          /(2*SPEC["trials_per_preparation"]))
    return {
        "round": 2045, "cases": cases, "S": rounded(S),
        "receiver_areas_four_or_one_of_four_seams": [rounded(x) for x in [S,*six]],
        "passive_source_distribution_both": [0.5, 0.125, 0.125, 0.125, 0.125],
        "passive_source_mean_both": rounded(1.25*S),
        "phase_off_receiver_mean_both": rounded(1.1*S),
        "area_difference_negative_minus_positive": rounded(S*float(dp)/2),
        "internal_energy_difference_in_e": str(dp*SPEC["gap_in_original_e"]),
        "area_differences_by_fixed_seam": [rounded(float(dp)*x) for x in gains],
        "minimum_sector_area_gap": rounded(min(gains)),
        "absolute_area_error_per_triangle_outward": eps_face,
        "area_systematic_difference_error_bound": rounded(error),
        "positive_area_contrast_after_systematics": rounded(S*float(dp)/2-error),
        "sampling_error_two_rates": rounded(sampling),
        "lower_detectable_rate_difference_on_stated_event": rounded(float(dp)-2*ep-sampling),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(calculate(), indent=2) + "\n").encode()
    file = HERE / "results.json"
    if args.check:
        if file.read_bytes().replace(b"\r\n", b"\n") != payload:
            raise SystemExit("Stored results differ")
    else:
        file.write_bytes(payload)
    print("2045 verified", hashlib.sha256(payload).hexdigest()[:12])


if __name__ == "__main__":
    main()
