"""Independent number-conserving two-carrier check of a common SU(2) route."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import math

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "independent_results.json"
I = np.eye(2, dtype=complex)
PAULI = np.array([[[0,1],[1,0]], [[0,-1j],[1j,0]], [[1,0],[0,-1]]], complex)
SINGLET = np.array([0., 1., -1., 0.]) / math.sqrt(2)
P0 = np.outer(SINGLET, SINGLET)
P1 = np.eye(4)-P0
TRIP = np.array([[1,0,0,0], [0,1/math.sqrt(2),1/math.sqrt(2),0], [0,0,0,1]]).T
# Two physical triplets contracted to a total singlet.
PAIR_REFERENCE = (np.kron(TRIP[:,0], TRIP[:,2])-np.kron(TRIP[:,1],TRIP[:,1])
                  +np.kron(TRIP[:,2],TRIP[:,0]))/math.sqrt(3)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=4e-12, rtol=0)


def su2(cosine, direction):
    v = np.asarray(direction, float)
    v /= np.linalg.norm(v)
    u = cosine*I + 1j*math.sqrt(max(0., 1-cosine**2))*np.einsum("a,aij->ij",v,PAULI)
    close(u.conj().T@u, I)
    close(np.linalg.det(u), 1)
    return u


def fringe(preparation, arm_a, arm_b):
    # Common two-rail label, unresolved internal exits, BOTH output counts.
    a, b = arm_a@preparation, arm_b@preparation
    plus, minus = (a+b)/2, (a-b)/2
    p, m = np.vdot(plus,plus).real, np.vdot(minus,minus).real
    close(p+m, 1)
    return p-m


def probability_return(u):
    chi = np.kron(u,I)@SINGLET
    return abs(np.vdot(SINGLET,chi))**2


def pair_observables(a, b):
    pair = np.kron(a,b)
    trip = fringe(PAIR_REFERENCE, np.eye(16), np.kron(pair,np.eye(4)))
    sing = fringe(SINGLET, np.eye(4), pair)
    survival = abs(np.vdot(SINGLET,pair@SINGLET))**2
    leak = (P0@pair@P1@pair.conj().T).trace().real/3
    x, y = (u.trace().real/2 for u in (a,b))
    close(sing, (a@b.conj().T).trace().real/2)
    close(3*trip, 4*x*y-sing)
    close(survival, sing**2)
    close(leak, (1-survival)/3)
    prediction = (2*(probability_return(a)+probability_return(b))-1)/3
    delta = 1-sing
    assert -delta-1e-12 <= trip-prediction <= delta/3 + 1e-12
    return trip, sing, delta, trip-prediction


def run():
    inp = json.loads((HERE/"inputs.json").read_bytes())
    base = su2(float(F(inp["arm_a_rotation_cos"])), [0,1,0])
    direction = [float(F(inp["relative_axis_xz"][0])),0.,float(F(inp["relative_axis_xz"][1]))]
    examples = {}
    for row in inp["fixtures"]:
        x = F(row["relative_trace_half"])
        u = su2(float(x), direction)
        long_arm = base@u
        # Independent forward routes prepare two Choi states; their SWAP
        # expectation is the same squared overlap as the actual reverse loop.
        left = np.kron(base,I)@SINGLET
        right = np.kron(long_arm,I)@SINGLET
        both = np.kron(left,right)
        swap = np.eye(16).reshape(4,4,16).transpose(1,0,2).reshape(16,16)
        close(np.vdot(both,swap@both), probability_return(u))
        big_a = np.kron(np.kron(base,base),np.eye(4))
        big_b = np.kron(np.kron(long_arm,long_arm),np.eye(4))
        v = (4*x*x-1)/3
        close(fringe(PAIR_REFERENCE,big_a,big_b),float(v))
        close(pair_observables(u,u)[:2], [float(v),1.])
        examples[row["name"]] = {
            "single_port_X_in_original_marker_contract": str(x*F(row["marker_overlap"])),
            "doublet_partner_return": str(x*x), "triplet_unmarked_X": str(v),
            "triplet_unmarked_plus_probability": str((1+v)/2)}

    bound_samples = 0
    for d in np.linspace(0,2,17):
        s = math.sqrt(d/2)
        # Equal vector quaternion parts attain the lower endpoint.
        lower = pair_observables(su2(s,[1,0,0]),su2(-s,[1,0,0]))
        c = math.sqrt(1-d/2)
        upper = pair_observables(su2(c,[0,1,0]),su2(c,[0,-1,0]))
        close([lower[2],lower[3],upper[2],upper[3]], [d,-d,d,d/3])
        bound_samples += 2
    rng = np.random.default_rng(1833)
    for _ in range(60):
        pair_observables(su2(rng.uniform(-1,1),rng.normal(size=3)),
                         su2(rng.uniform(-1,1),rng.normal(size=3)))
    # An SU(2) scalar acts only with two carriers occupying the chosen long arm.
    sector_phase = P0-P1
    close(fringe(PAIR_REFERENCE, np.eye(16),np.kron(sector_phase,np.eye(4))), -1)
    close(fringe(SINGLET,np.eye(4),sector_phase),1)
    close(P0@sector_phase@P1,0)
    center_fringe = []
    for signs in (((1,1),(-1,-1)), ((1,1),(1,-1),(-1,1),(-1,-1))):
        records = []
        for s, t in signs:
            trip, sing, _, _ = pair_observables(s*I, t*I)
            close([probability_return(s*I), probability_return(t*I), sing**2], [1,1,1])
            records.append([sing, trip])
        center_fringe.append(np.mean(records, axis=0))
    close(center_fringe, [[1,1],[0,0]])
    diff = abs(F(examples["partial_route_record"]["triplet_unmarked_plus_probability"])
               -F(examples["coherent_comparator"]["triplet_unmarked_plus_probability"]))
    return {"schema": 1, "actual_main_fixtures": examples,
            "positive_port_gap_erased_markers": str(diff),
            "iid_trials_single_known_hypothesis_error_le_point05":
                math.ceil(2*math.log(20)/float(diff)**2),
            "attained_asynchrony_boundary_cases": bound_samples,
            "noncoincident_noncommuting_test_cases": 60,
            "random_common_center_vs_independent_centers": {
                "both_single_particle_partner_return": 1,
                "both_singlet_survival": 1,
                "common_signed_singlet_and_triplet": [1,1],
                "independent_signed_singlet_and_triplet": [0,0]},
            "triplet_contact_at_identity": {"single_calibrations": 1,
                "signed_singlet": 1, "triplet_fringe_without_with_contact": [1,-1]}}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.check:
        if result != json.loads(OUT.read_bytes()):
            raise SystemExit("Stored independent results differ.")
    else:
        OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("1833 independent PASS", sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
