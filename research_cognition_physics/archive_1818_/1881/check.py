"""Certify the original fermion-pair vertex with a separately prepared colour reference."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import runpy
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-12, rtol=2e-12)


def original_objects():
    previous = (HERE / CFG["birth_configuration"]).resolve()
    seed = previous.parent / json.loads(previous.read_bytes())["seed_code"]
    sys.path.insert(0, str(seed.resolve().parent))
    try:
        birth = runpy.run_path(str(seed))["ENCODE"]
    finally:
        sys.path.pop(0)
    one = runpy.run_path(str(HERE / CFG["original_material_vertices"]))
    first, second, _ = one["vertices"]()
    # Keep all 36 input colours/spins; fix only the unused third species slot for V.
    vertex = first.reshape(3, 6, 36, 6)[:, 0, :, 0]
    close(first, np.kron(vertex, np.eye(6)))
    return birth, vertex, first, second


def parity(perm):
    return (-1)**sum(a > b for a,b in itertools.combinations(perm, 2))


def alternating(count):
    dim = 3**count
    eye = np.eye(dim).reshape((3,)*count + (dim,))
    return sum(parity(p)*eye.transpose((*p, count)).reshape(dim,dim)
               for p in itertools.permutations(range(count))) / math.factorial(count)


def probability(state, effect):
    return float(np.vdot(state, effect@state).real)


def execute():
    birth, vertex, first, second = original_objects()
    singlet = np.array([0, 1, -1, 0])/math.sqrt(2)
    seeded = birth @ [0.,1.]
    close(abs(np.vdot(seeded, singlet))**2, 1)
    close(np.vdot(birth@[1.,0.], singlet), 0)
    anti2,anti3 = alternating(2),alternating(3)
    close(anti2@anti2, anti2)
    close(anti3@anti3, anti3)
    close(np.trace(anti2), 3)
    close(np.trace(anti3), 1)
    # Row = active pair, column = conjugate pair in the same indexed order.
    initial = np.eye(9)/3
    prepared = anti2 @ initial
    prep_rate = float(np.linalg.norm(prepared)**2)
    prepared /= math.sqrt(prep_rate)
    close(prep_rate, 1/3)
    close(prepared@prepared.T, anti2/3)
    close(prepared.T@prepared, anti2/3)
    # The indexed ordering of the legacy CAR tensor is (i,alpha,j,beta).
    pair = np.einsum("ijr,ab->iajbr",prepared.reshape(3,3,9),
                     seeded.reshape(2,2)).reshape(36,9)
    # Calibrate the three-anti-colour test from address permutations alone.
    abc = 3*1+2  # |0,1,2>
    volume = anti3[:,abc]/np.linalg.norm(anti3[:,abc])
    loader = pair @ volume.conj().reshape(3,9).T
    close(loader.conj().T@loader, np.eye(3)/9)
    transfer = vertex @ loader
    close(transfer, np.eye(3)*transfer[0,0])
    close(abs(transfer[0,0]), 1/3)
    out = (vertex @ pair).ravel()
    close(probability(out, anti3), 1)
    close(np.outer(out, out.conj()), anti3)

    def marked(project):
        return (project @ out.reshape(3,9)).ravel()

    projectors = [np.diag(row) for row in np.eye(3)]
    phase = np.diag([1,1,-1])
    raw = {"ideal":out, "phase_flip_outside_two_directions":marked(phase),
           "occupation_fails_in_third_direction":marked(np.diag([1,1,0]))}
    scores = {key: [float(np.vdot(ket,ket).real), probability(ket,anti3)]
              for key,ket in raw.items()}
    branches = [marked(p) for p in projectors]
    scores["orthogonal_environment_copy_of_output_colour"] = [
        sum(float(np.vdot(ket,ket).real) for ket in branches),
        sum(probability(ket,anti3) for ket in branches)]
    close(scores["phase_flip_outside_two_directions"], [1,1/9])
    close(scores["occupation_fails_in_third_direction"], [2/3,4/9])
    close(scores["orthogonal_environment_copy_of_output_colour"], [1,1/3])

    # Direct-sum output flag is counted as failure; no division by occupancy.
    for name in scores:
        scores[name] = [round(float(x),12) for x in scores[name]]
    spin_effect = np.outer(singlet, singlet)
    bare = np.einsum("ijklmN,abAB,oO->iajbkolAmBNO",
                     anti3.reshape((3,)*6),spin_effect.reshape(2,2,2,2),
                     np.eye(2)).reshape(216,216)
    reverse = first.T @ second.T  # use separately prepared c,f and V in reverse
    close(reverse.T @ bare @ reverse, np.eye(2))
    close(bare, reverse @ reverse.T)
    for charge_table in ("charges_in_thirds","resonance_energy_units"):
        val = CFG[charge_table]
        assert val["c"] == val["a"]+val["b"] and val["h"] == val["c"]+val["f"]
    q = CFG["root_center_charge"]
    assert (-q)%3 == 1 and 2*(-q)%3 == q
    angles = CFG["clock_angles_in_units_gt_over_hbar"]
    return {
        "conditional_preparation_probability":round(prep_rate,12),
        "prepared_colour_schmidt_rank":int(np.linalg.matrix_rank(prepared)),
        "heralded_loader_raw_probability_per_two_pairs_and_offered_unknown_c":round(prep_rate/9,12),
        "loader_success_for_every_offered_state_after_pair_preparation":round(1/9,12),
        "loader_then_candidate_vertex_preserves_choi_at_resonance":1,
        "seed_spin_singlet_probabilities_for_father_1_0_mixed":[1,0,0.5],
        "forward_results_occupancy_and_full_joint_pass":scores,
        "forward_per_two_pairs_and_active_odd_spin_seed":
            {name:round(vals[1]*prep_rate,12) for name,vals in scores.items()},
        "two_clock_settings_ideal_forward_per_two_pairs":
            [round(math.sin(t)**2*prep_rate,12) for t in angles],
        "reverse_all_spins_joint_pass":round(float(np.trace(reverse.T@bare@reverse)/2),12),
        "reverse_test_effect_full_input_rank":int(np.linalg.matrix_rank(bare)),
        "max_half_diamond_error_at_registered_choi_bound":
            round(min(1,3*math.sqrt(CFG["example_choi_infidelity_upper_bound"])),12)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    result = execute()
    target = HERE / "results.json"
    if parser.parse_args().check:
        if result != json.loads(target.read_bytes()):
            raise SystemExit("Mismatch with saved 1881 receipts.")
        print("1881 verified", hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
    else:
        target.write_text(json.dumps(result,indent=2)+"\n", encoding="utf8")
