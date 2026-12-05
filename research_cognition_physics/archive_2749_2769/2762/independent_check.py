"""Evaluate the two recoil-bin spin instruments with named real registers."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np


def swap_matrix(slot):
    result = np.zeros((8, 8))
    for i in range(8):
        bits = [(i >> (2 - j)) & 1 for j in range(3)]
        bits[0], bits[slot] = bits[slot], bits[0]
        result[4*bits[0]+2*bits[1]+bits[2], i] = 1
    return result


def detector_kraus(a, b, c, d):
    identity = np.eye(2)
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    singlet = np.array([0, 1, -1, 0]) / np.sqrt(2)
    target_states = [np.kron(op, identity) @ singlet for op in [identity] + paulis]
    source = np.kron(identity, singlet[:, None])
    selected = (c*np.eye(8) + d*swap_matrix(2)) @ (a*np.eye(8) + b*swap_matrix(1))
    matrices = [np.kron(identity, bell.conj()[None, :]) @ selected @ source
                for bell in target_states]
    coeffs = [a*c + (b*c+a*d-b*d)/2] + [(b*c-a*d-b*d)/2]*3
    return matrices, coeffs, [identity] + paulis


def run():
    rng = np.random.default_rng(2762)
    canonical = np.array([1, 0, 0, 1]) / np.sqrt(2)
    entangled = rng.normal(size=4) + 1j*rng.normal(size=4)
    entangled /= np.linalg.norm(entangled)
    defects = []
    for j in range(20):
        different_species = rng.uniform(.17, .95, 2)
        phase = rng.uniform(-np.pi, np.pi, (2, 2))
        channels = different_species[:, None] * np.exp(1j*phase)
        # Real finite angular blocks, independent phases for exchange symmetry sectors.
        a, c = np.mean(channels, axis=1)
        b, d = (channels[:, 0] - channels[:, 1])/2
        mats, coeffs, paulis = detector_kraus(a, b, c, d)
        successes = []
        for k, coeff, correction in zip(mats, coeffs, paulis):
            defects.append(np.linalg.norm(k - coeff*correction))
            joint = np.kron(np.eye(2), k) @ entangled
            undone = np.kron(np.eye(2), correction) @ joint
            defects.append(np.linalg.norm(undone - coeff*entangled))
            successes.append(float(np.vdot(joint, joint).real))
        defects.append(abs(sum(successes) - np.prod(different_species**2)))

    mats, _, paulis = detector_kraus(0, 1, 0, 1)
    pair_outputs = [np.kron(np.eye(2), k) @ canonical for k in mats]
    probabilities = [float(np.vdot(state, state).real) for state in pair_outputs]
    unflagged = sum(np.outer(v, v.conj()) for v in pair_outputs)
    corrected = [np.kron(np.eye(2), op) @ v for op, v in zip(paulis, pair_outputs)]
    reported = sum(np.outer(v, v.conj()) for v in corrected)
    defects += [np.linalg.norm(unflagged - np.eye(4)/4),
                np.linalg.norm(reported - np.outer(canonical, canonical.conj()))]
    assert max(defects) < 1e-12
    assert min(probabilities) > .249999 and max(probabilities) < .250001
    return {"round": 2762, "complex_angular_trials": 20, "max_defect_below": 1e-12,
            "both_full_swaps_target_labels": [round(v, 9) for v in probabilities],
            "before_label_entanglement_fidelity": round(float((canonical @ unflagged @ canonical).real), 9),
            "after_causal_correction_entanglement_fidelity": round(float((canonical @ reported @ canonical).real), 9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(), indent=2) + "\n").encode("utf8")
    file = Path(__file__).with_name("independent_results.json")
    if args.check:
        assert file.read_bytes() == data
    else:
        file.write_bytes(data)
    print("2762 independent", hashlib.sha256(data).hexdigest()[:12])
