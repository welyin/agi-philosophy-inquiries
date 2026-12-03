"""Joint trine pages on the seed's actual return port and a finite heat readout."""

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
IDENTITY = np.eye(2)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)


def numbers(values):
    return np.round(values, 11).tolist()


def born_ensemble(source_file):
    sys.path.insert(0, str(source_file.parent.resolve()))
    try:
        birth = runpy.run_path(str(source_file))
        pair = birth["born_pair"]()
        birth["three_result_instrument"](pair)
    finally:
        sys.path.pop(0)
    stop = np.diag([math.sqrt(2/3), 0.0])
    keep = np.diag([math.sqrt(1/3), 1.0])
    flip = np.array([[0, 1], [1, 0]])
    trine = [stop.T @ stop] + [keep.T @ (IDENTITY + sign*flip) @ keep / 2
                               for sign in (1, -1)]
    subnormalized = [birth["remote_state"](pair, effect) for effect in trine]
    close(np.trace(subnormalized, axis1=1, axis2=2), np.ones(3)/3)
    rays = np.real_if_close(3*np.asarray(subnormalized))
    close(rays.sum(axis=0), 1.5*IDENTITY)
    close(np.linalg.eigvalsh(rays), [[0, 1]]*3)
    assert np.linalg.matrix_rank(rays.reshape(3, 4)) == 3
    return pair, rays, np.array(trine)


def make_joint(rays, probability, shared_label):
    """The same flag, trine/antitrine switch and fair order bit in both circuits."""
    joint = np.zeros((3, 3, 2, 2))
    turn = np.array([[0, -1], [1, 0]])
    for k in range(3):
        joint[k, k] += (1-probability)*2*rays[k]/3
        complement = turn.T @ rays[k] @ turn
        close(complement, IDENTITY-rays[k])
        i, j = [label for label in range(3) if label != k]
        for first, second in [(i, j), (j, i)]:
            target = first if shared_label else second
            joint[first, target] += probability*complement/3
    return joint


def statistics(pair, rays, remote, joint):
    close(joint.sum(axis=(0, 1)), IDENTITY)
    assert np.linalg.eigvalsh(joint).min() >= -1e-13
    # Full remote/public/public table; no conditioning on the locally reported pages.
    vec = pair.reshape(-1)
    triplets = np.array([[[np.vdot(vec, np.kron(effect, f) @ vec).real
                           for f in remote] for effect in row] for row in joint])
    close(triplets.sum(axis=(0, 1)), [1/3]*3)
    public = triplets.sum(axis=2)
    match = np.array([np.trace(triplets.sum(axis=axis)) for axis in (1, 0)])
    false_hits = [sum(np.trace((IDENTITY - rays[k]) @ margin[k]).real
                      for k in range(3))/3
                  for margin in (joint.sum(axis=1), joint.sum(axis=0))]
    close(false_hits, 2/3 - match)
    disagree = public.sum() - np.trace(public)
    assert disagree <= 3*sum(false_hits) + 1e-13
    return public, match, disagree


def read_after_birth(source_file, rays, trine):
    # Read the actual right first-window flag and recover the physical left return.
    original = runpy.run_path(str(source_file))
    code, survivors = original["original"]()
    z = np.diag([1., -1.])
    close(np.kron(z, z) @ code, code @ z)
    for ray in rays:
        state = (code @ ray @ code.conj().T).reshape(2, 2, 2, 2)
        close(np.trace(state, axis1=0, axis2=2), IDENTITY/2)
        close(np.trace(state, axis1=1, axis2=3), IDENTITY/2)
    corrected = [math.sqrt(2)*op.conj().T @ op for op in survivors]
    for op in corrected:
        close(op, IDENTITY/math.sqrt(2))
    scores = []
    for logical in (IDENTITY, z):
        effects = [sum(logical.T @ op.conj().T @ f @ op @ logical
                       for op in corrected) for f in trine]
        scores.append(sum(np.trace(rays[i] @ effects[i]).real for i in range(3))/3)
    close(scores, [2/3, 1/3])
    return {"branch_flag_probabilities": [0.5, 0.5],
            "both_single_leaf_marginals_on_each_remote_ray": "I/2",
            "remote_match_late_reader_without_and_with_ZZ": numbers(scores),
            "remote_match_early_sealed_page_without_and_with_ZZ": numbers([2/3, 2/3])}


def calculate():
    data = json.loads((HERE/"inputs.json").read_bytes())
    settings = json.loads((HERE/data["material_lineage"]).read_bytes())
    assert len(settings["remote_settings"]) == 3
    pair, rays, remote = born_ensemble(HERE/data["birth_program"])
    separated = read_after_birth(HERE/data["separated_children_program"], rays, remote)
    calorimeter = runpy.run_path(str(HERE/data["calorimeter_program"]))
    heat_inputs = json.loads((HERE/data["calorimeter_inputs"]).read_bytes())
    levels = heat_inputs["weight_levels"]
    bath = np.array([9, 3, 3, 1])/16
    assert levels == 5 and heat_inputs["weight_ready_level"] == 2
    gate = calorimeter["energy_gate"](levels)

    for i in range(3):
        for j in range(i):
            close(np.linalg.eigvalsh(2*IDENTITY-rays[i]-rays[j]), [0.5, 1.5])
    rows = {}
    for raw in data["choice_probabilities"]:
        probability = float(Fraction(raw))
        rivals = [make_joint(rays, probability, shared) for shared in (False, True)]
        close(rivals[0].sum(axis=0), rivals[1].sum(axis=0))
        close(rivals[0].sum(axis=1), rivals[1].sum(axis=1))
        models = {}
        for mode, joint, expected in zip(("opposite_order", "copied_order"),
                                         rivals, (probability, 0)):
            public, match, disagree = statistics(pair, rays, remote, joint)
            close(match, [2/3-probability/6]*2)
            close(disagree, expected)
            heat, heat_dist = calorimeter["compare"](public, (0, 1, 2), bath, gate)
            close(heat, disagree-0.5)
            models[mode] = {"matching_remote_label_L_R": numbers(match),
                            "public_joint_probabilities": numbers(public),
                            "disagreement": round(float(disagree), 11),
                            "bath_gain_in_gaps": round(float(heat), 11),
                            "heat_probabilities_minus_two_to_plus_two": numbers(heat_dist)}
        rows[raw] = models
    # Complex effects allowed: verify the bound on a complete, genuinely complex instrument.
    rng = np.random.default_rng(1999)
    raw = rng.normal(size=(9, 2, 2)) + 1j*rng.normal(size=(9, 2, 2))
    weights = raw.conj().transpose(0, 2, 1) @ raw
    eig, basis = np.linalg.eigh(weights.sum(axis=0))
    normalize = (basis*(eig**-0.5)) @ basis.conj().T
    arbitrary = (normalize @ weights @ normalize).reshape(3, 3, 2, 2)
    assert np.max(abs(arbitrary.imag)) > .01
    statistics(pair, rays, remote, arbitrary)

    config = data["sampling_example"]
    width = math.sqrt(math.log(3/config["alpha"])/(2*config["accepted_trials_per_batch"]))
    return {"remote_probabilities": numbers(np.trace(remote, axis1=1, axis2=2)/2),
            "distinct_forbidden_sum_eigenvalues": [0.5, 1.5],
            "common_bound_coefficient_on_sum_of_false_hits": 3,
            "explicit_real_routings": rows,
            "after_physical_split": separated,
            "sampling_one_sided_three_estimates_radius": round(width, 11),
            "sampling_nominal_excess_required_without_systematics": round(7*width, 11),
            "observation": None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calculate()
    output = HERE/"results.json"
    if args.check:
        if results != json.loads(output.read_bytes()):
            raise SystemExit("1999 stored results differ")
    else:
        output.write_bytes((json.dumps(results, indent=2) + "\n").encode())
    print("1999 verified", hashlib.sha256(output.read_bytes()).hexdigest()[:12])
