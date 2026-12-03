"""Six addressed modes, three-site effects, positive-control and held-out queries."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TRIPLES = list(itertools.combinations(range(6), 3))
FOURS = list(itertools.combinations(range(6), 4))


def wedge(columns):
    """Exterior cube in the orthonormal, increasing-index address basis."""
    coords = np.array([np.linalg.det(columns[list(t), :]) for t in TRIPLES])
    return coords / np.linalg.norm(coords)


def projector(columns):
    basis, _ = np.linalg.qr(columns)
    return basis @ basis.conj().T


def prob(effect, state):
    return float(np.vdot(state, effect @ state).real)


def kernel_dimension(state):
    # A nonzero decomposable 3-vector has a 3-dimensional annihilator v ^ state.
    exterior = np.zeros((len(FOURS), 6), complex)
    for row, indices in enumerate(FOURS):
        for slot, j in enumerate(indices):
            others = indices[:slot] + indices[slot + 1:]
            exterior[row, j] = (-1)**slot * state[TRIPLES.index(others)]
    return 6 - int(np.linalg.matrix_rank(exterior, tol=1e-9))


def split_tensor():
    # Schmidt matrix of the single six-piece determinant for a 3|3 address split.
    coefs = np.zeros((20, 20))
    for i, a in enumerate(TRIPLES):
        b = tuple(k for k in range(6) if k not in a)
        parity = sum(x > y for x in a for y in b)
        coefs[i, TRIPLES.index(b)] = (-1)**parity / np.sqrt(20)
    return coefs


def round_list(numbers):
    return [round(float(x), 10) for x in numbers]


def run():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    basis = np.eye(6, dtype=complex)
    e, f = basis[:, :3], basis[:, 3:]
    states = [wedge(x) for x in (e, f, e+f, e-f)]
    all_four = np.column_stack(states)
    ideal = projector(all_four)
    frame = np.linalg.eigvalsh(all_four.conj().T @ all_four)
    assert np.allclose(frame, [.5, .5, 1.5, 1.5])
    split = split_tensor()
    assert np.allclose(split @ split.conj().T, np.eye(20)/20)

    # Measure three independent rank-three folder filters on the first three pieces.
    # An unlabelled 3-plane has one surviving exterior state, including for complex T.
    conditional = []
    for q in (0., 1., -1., .4+.7j):
        keep = wedge(e + q*f)
        conjugate_side = wedge(f - np.conj(q)*e)
        unnormalized = split.T @ conjugate_side.conj()
        herald_rate = float(np.vdot(unnormalized, unnormalized).real)
        overlap = abs(np.vdot(keep, unnormalized))**2 / herald_rate
        assert np.isclose(herald_rate, .05) and np.isclose(overlap, 1.)
        conditional.append([round(herald_rate, 10), round(float(overlap), 10)])

    # A fourth receiving direction outside the ideal fit keeps the old trace and
    # all first three checks. The unused Slater has two matching colour-address indices.
    outsider = wedge(basis[:, [0, 1, 3]])
    assert np.allclose(ideal @ outsider, 0)
    mutant = projector(np.column_stack(states[:3] + [outsider]))
    mutant_probs = round_list(prob(mutant, s) for s in states)
    assert mutant_probs == [1., 1., 1., .25]
    one_plane_mutant = projector(np.column_stack([states[0], states[1], outsider,
                                                   wedge(basis[:, [2, 4, 5]])]))
    pair = split.reshape(-1)  # The real signed Schmidt coordinates of the original root.
    both_rate = np.vdot(pair, np.kron(one_plane_mutant, one_plane_mutant) @ pair).real
    assert np.isclose(both_rate, .2)

    new_modes = np.column_stack([e[:, 0], e[:, 1]+f[:, 1], e[:, 2]+1j*f[:, 2]])
    held = prob(ideal, wedge(new_modes))
    tagged_phase = np.diag([1, 1, 1, -1, 1, 1])
    altered = prob(ideal, wedge(tagged_phase @ (e+f)))
    assert np.isclose(held, .5) and np.isclose(altered, 1/3)
    family = [kernel_dimension(wedge(e + z*f)) for z in (0, 1, -2, 1j, .4+.7j)]
    mixed = (states[0]+states[1])/np.sqrt(2)
    assert family == [3]*5 and kernel_dimension(mixed) == 0
    # Generic single-mode mixing of the two address folders need not preserve the receipt.
    gap = sum(1 - prob(ideal, s) for s in states)
    assert abs(gap) < 1e-12
    eps = cfg["per_calibration_conditional_miss_bound"]
    eta = 20*cfg["unconditional_single_probability_error"]
    effect_err = (eta + 2*4*eps/frame[0])**.5
    return {
        "supported_exterior_dimension":20, "calibration_span":int(np.linalg.matrix_rank(all_four)),
        "six_determinant_single_receiver":round(float(np.trace(ideal).real/20), 10),
        "opposite_three_individual_fixed_order_per_launch":round(1/120, 10),
        "opposite_plane_herald_and_pure_overlap_real_and_complex":conditional,
        "frame_eigenvalues":round_list(frame),
        "bad_rank_four_first_three_and_fourth":mutant_probs,
        "bad_single_calibration_but_both_flags":round(float(both_rate), 10),
        "bad_single_calibration_second_plane":round(prob(one_plane_mutant, states[2]), 10),
        "held_out_three_mixed_local_polarizations":round(held, 10),
        "tagged_single_particle_phase_on_graph_plus":round(altered, 10),
        "source_then_remote_herald_and_receiver":round(held/20, 10),
        "state_annihilator_on_curve":family, "state_annihilator_off_curve_in_span":kernel_dimension(mixed),
        "worst_all_tests_effect_error_bound":round(float(effect_err), 10)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(), ensure_ascii=False, indent=2) + "\n").encode()
    target = HERE / "results.json"
    if args.check:
        if target.read_bytes() != data:
            raise SystemExit("2575 results mismatch")
    else:
        target.write_bytes(data)
    print("2575", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
