"""Two direction histories, the original 80-state calorimeter, and a paid pointer."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H = (0, 1, 1, 2)
GIBBS = np.diag([9, 3, 3, 1])/16
EYE = np.eye(4, dtype=complex)
SWAP = EYE[:, [0, 2, 1, 3]]
PHASE = np.diag([1, 1, -1, 1])


def near(a, b):
    np.testing.assert_allclose(a, b, atol=2e-13, rtol=0)


def index(pointer, bath, weight):
    return (4*pointer+bath)*5+weight


def material_contact():
    U = np.zeros((80, 80))
    energy = np.zeros(80)
    for e in range(4):
        for r in range(4):
            for n in range(5):
                origin = index(e, r, n)
                final = n+H[r]-H[e]
                dest = index(r, e, final) if 0 <= final <= 4 else origin
                U[dest, origin] = 1
                energy[origin] = H[r]+n
    near(U.T @ U,np.eye(80))
    near(U * energy[None,:],energy[:,None] * U)
    return U[:,[index(0,r,2) for r in range(4)]]


def effects():
    point = [np.diag(row) for row in np.eye(4)]
    return {
        "unread": [np.eye(80)],
        "heat": [np.kron(np.eye(16),np.diag(np.eye(5)[2+h])) for h in (0,1,2)],
        "address": [np.kron(p,np.eye(20)) for p in point],
        "exchange": [np.kron((EYE+sign*SWAP)/2,np.eye(20)) for sign in (1,-1)],
    }


def analyze(W, readouts, isometry):
    branches = [isometry, isometry @ W]
    near(W @ np.diag(H),np.diag(H) @ W)
    near(W.conj().T @ W,EYE)
    marginals = [v @ GIBBS @ v.conj().T for v in branches]
    near(marginals[0],marginals[1])
    overlap = {}
    weights = {}
    for key,data in readouts.items():
        overlap[key] = [np.trace(branches[0].conj().T @ effect @ branches[1] @ GIBBS)
                        for effect in data]
        weights[key] = [np.trace(effect @ marginals[0]).real for effect in data]
        near(sum(weights[key]),1)
    return overlap, weights


def clean(x):
    return round(float(np.real(x)),12)


def run():
    v = material_contact()
    readouts = effects()
    candidates = {}
    for name, W in {"physical_swap": SWAP, "sign_on_10": PHASE,
                    "minus_on_all_excited": np.diag([1,-1,-1,-1])}.items():
        z, w = analyze(W,readouts,v)
        vis = {k:sum(abs(c) for c in s) for k,s in z.items()}
        near(w["heat"],[9/16,6/16,1/16])
        if name != "minus_on_all_excited":
            near(z["heat"],[9/16,0,1/16])
            near(w["exchange"],[13/16,3/16])
            near(vis["unread"],[5/8])
        candidates[name] = {
            "heat_event_coherences_0_minus1_minus2": list(map(clean,z["heat"])),
            "outcome_corrected_visibility": {k:clean(c) for k,c in vis.items()},
            "pointer_swap_outcome_signed_coherences": list(map(clean,z["exchange"])),
            "Bell_fidelity_with_swap_outcome": clean((1+vis["exchange"])/2),
        }
    near(candidates["physical_swap"]["outcome_corrected_visibility"]["exchange"],1)
    near(candidates["sign_on_10"]["outcome_corrected_visibility"]["exchange"],5/8)
    near(candidates["physical_swap"]["outcome_corrected_visibility"]["address"],5/8)
    near(candidates["sign_on_10"]["outcome_corrected_visibility"]["address"],1)
    near(candidates["minus_on_all_excited"]["outcome_corrected_visibility"]["unread"],1/8)
    # For each intermediate shell trace construct both boundary phases explicitly.
    for radius in np.linspace(0, 3/8, 13):
        angle = np.arccos(np.clip(radius/(3/8),0,1))
        for sign in (-1,1):
            W = np.diag([1,sign*np.exp(1j*angle),sign*np.exp(-1j*angle),sign])
            z = np.diag(W)*np.diag(GIBBS)
            heat = abs(z[0])+abs(z[1]+z[2])+abs(z[3])
            near(heat,5/8+radius)
            near(abs(sum(z)), heat if sign == 1 else 9/8-heat)
    return {
        "heat_over_gap": {"values": [0,-1,-2], "weights": ["9/16","3/8","1/16"],
                          "mean": "-1/2", "weight_initial": 2, "weight_final": [2,3,4]},
        "sharp_region": {"C_heat_low": "5/8","C_heat_high":"1",
                         "C_blind_low_at_fixed_C_heat":"9/8-C_heat","C_blind_high":"C_heat"},
        "gates": candidates,
        "matched_swap_pointer_challenge_Bell_fidelity_gap_given_first_collision":"3/16",
        "gap_per_raw_input_of_two_Bell_test_pairs":"3/64",
        "gap_per_double_tree_preparation_attempt":"3/256",
        "heat_only_certificate_example_C_blind_upper_0p16_and_p0_lower_0p5575": 0.955,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    payload=(json.dumps(run(),ensure_ascii=False,indent=2)+"\n").encode()
    target=HERE/"independent_results.json"
    if args.check:
        if payload!=target.read_bytes():
            raise SystemExit("2038 independent result differs")
    else:
        target.write_bytes(payload)
    print("2038 independent",hashlib.sha256(payload).hexdigest()[:12])

