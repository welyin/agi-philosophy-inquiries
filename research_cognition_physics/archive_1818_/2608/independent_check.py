"""Two periodic-link preparations with identical complete one-face marginals."""
import argparse
import hashlib
import json
import math
from pathlib import Path


NX, NY, L = 4, 5, 160
FACES = NX * NY
ROOT = (3, 4)
P, Q = (0, 0), (1, 2)


def boundaries(face):
    i, j = face
    return {("x", i, j): 1, ("y", (i+1) % NX, j): 1,
            ("x", i, (j+1) % NY): -1, ("y", i, j): -1}


def r(x):
    return float(f"{x:.11g}")


def calculate():
    f = FACES
    theta = 2 * math.pi/f
    c = f * (1 - math.cos(theta))
    faces = [(i, j) for i in range(NX) for j in range(NY)]
    oriented = [(edge, sign) for face in faces for edge, sign in boundaries(face).items()]
    edge_counts = {edge: [s for e, s in oriented if e == edge] for edge, _ in oriented}
    assert len(edge_counts) == 2*f and all(sorted(ss) == [-1, 1] for ss in edge_counts.values())
    assert set(boundaries(P)).isdisjoint(boundaries(Q)) and ROOT not in (P, Q)
    A = [[2*((i+b) % 2) for i, j in faces] for b in (0, 1)]
    B = [[2*b for _ in faces] for b in (0, 1)]
    for i in range(f):
        assert sorted(p[i] for p in A) == sorted(p[i] for p in B) == [0, 2]
    assert [sum(p)//f for p in A] == [1, 1] and [sum(p)//f for p in B] == [0, 2]
    for pattern in A+B:
        assert sum(pattern) % f == 0
        assert math.isclose(sum(1-math.cos(theta*(n-1)) for n in pattern), c)

    sine = [math.sqrt(2/(L+1)) * math.sin(math.pi*(i+1)/(L+1)) for i in range(L)]
    assert abs(sum(a*a for a in sine)-1) < 1.e-12
    v = sum(a*b for a, b in zip(sine, sine[1:]))
    assert abs(v - math.cos(math.pi/(L+1))) < 1.e-13
    deficit = (f-1)*(1-v) + 1-v**(f-1)
    assert 1+math.cos(2*theta) > c and c < 1
    e = [i-L//2 for i in range(L)]
    mu = sum(n*a*a for n, a in zip(e, sine))
    variance = sum((n-mu)**2*a*a for n, a in zip(e, sine))
    source_energy = (4*f-4)*variance + 4*mu**2

    def dark_rate(patterns):
        out = []
        p, q = faces.index(P), faces.index(Q)
        for row in patterns:
            phase = theta*(row[p]-row[q])
            out.append((1-v*v*math.cos(phase))/2)
        return sum(out)/len(out)

    dark_a, dark_b = dark_rate(A), dark_rate(B)
    assert abs(dark_a-dark_b - v*v*(1-math.cos(2*theta))/2) < 1.e-13
    additive_error = .001
    n = 32
    missed_a = (1-dark_a+additive_error)**n
    incorrect_b = 1-(1-dark_b-additive_error)**n
    assert max(missed_a, incorrect_b) < .05

    eta, failure = .05, .05
    max_dark = eta*c/(2*f)
    n0 = math.ceil(math.log(failure)/math.log1p(-max_dark))
    n1 = math.ceil(math.log(failure)/math.log1p(-(max_dark-1.e-4)))
    assert (1-max_dark)**n0 <= failure < (1-max_dark)**(n0-1)
    lower_tail = lambda trials, needed: math.exp(-(trials/4-needed)**2/(2*trials/4))
    D = 2*f*(L+3)**2
    assert 2*f*(L+2)**2 < D
    return {
        "faces": f, "periods": [NX, NY], "sine_register_length": L,
        "ideal_sector_labels_A_B": [[1, 1], [0, 2]],
        "centered_classical_cost_each_pattern": r(c), "shift_overlap": r(v),
        "excess_cost_relative_to_planted_pattern": r(deficit),
        "probability_outside_planted_sector_upper": r(deficit/c),
        "compact_angle_bump_exact_sector_mean_electric_energy_over_kappa":
            round((f-1)*math.pi**2/(theta/(3*(f-1)))**2),
        "finite_sine_mean_electric_energy_over_kappa": r(source_energy),
        "random_two_loop_test": {"two_faces": [P, Q], "probabilities_of_dark_A_B": [r(dark_a), r(dark_b)],
            "accepted_copies": n, "absolute_dark_probability_calibration_error": additive_error,
            "error_bounds_missed_A_and_false_A": [r(missed_a), r(incorrect_b)],
            "raw_attempts_with_two_fair_guards": 260,
            "shortage_probability_chernoff_upper": r(lower_tail(260, n))},
        "universal_zero_dark_test": {"wrong_sector_target": eta, "one_sided_error": failure,
            "accepted_copies_at_zero_error_or_1e_minus4": [n0, n1],
            "probability_zero_dark_at_perfect_uniform_sine_plant": r((1-deficit/(2*f))**n0),
            "raw_attempts_for_zero_error_readout_and_two_fair_guards": 11000,
            "shortage_probability_chernoff_upper": r(lower_tail(11000, n0))},
        "exact_energy_guard_D_in_kappa_if_uniform_edge_cost": D,
        "scheduled_single_face_circuits_per_preparation_upper": (f-1)*(L//2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    blob = (json.dumps(calculate(), sort_keys=True, indent=2) + "\n").encode("utf-8")
    target = Path(__file__).with_name("independent_results.json")
    if args.check:
        if target.read_bytes() != blob:
            raise SystemExit("stored results differ")
    else:
        target.write_bytes(blob)
    print(hashlib.sha256(blob).hexdigest()[:12])
