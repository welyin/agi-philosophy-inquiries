"""Keep an explicit inaccessible history marker and read one finite thermal receiver."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ANCHOR = np.array([1., 0., 0.])
TARGET = np.outer(ANCHOR, ANCHOR)
A = np.eye(3) / (3*np.sqrt(27))
B = (TARGET - np.eye(3)/3) / np.sqrt(27)


def one_record(overlap, phase):
    # Both alternatives retain an actual record. Only their business outputs
    # can interfere at the local read head. The record itself is not erased.
    first = np.array([1., 0.])
    second = np.array([overlap*np.exp(1j*phase), np.sqrt(1-overlap**2)])
    marker_difference = np.outer(first, first) - np.outer(second, second.conj())
    distinguishability = np.abs(np.linalg.eigvalsh(marker_difference)).sum()/2
    # The two terms are the scalar and traceless-tensor contractions of round 2361,
    # each including the 1/sqrt(2) from the balanced coherent reference.
    amplitudes = np.kron(A, first[:, None]) + np.kron(B, second[:, None])
    thermal = np.diag([.75, .25])
    payer = np.diag([0., 1.])
    swap = np.eye(4).reshape(2, 2, 2, 2).transpose(1, 0, 2, 3).reshape(4, 4)
    occupations = np.repeat([0, 1], 2) + np.tile([0, 1], 2)
    assert np.allclose(swap @ np.diag(occupations), np.diag(occupations) @ swap)
    energy_deltas = np.tile([0, 1], 2)[:, None] - np.tile([0, 1], 2)[None, :]
    transitions = abs(swap)**2 * np.diag(np.kron(payer, thermal))[None, :]
    prob_heats_if_accepted = transitions[energy_deltas == 1].sum()

    accepted = np.diag(amplitudes.conj().T @ amplitudes).real
    click_parallel, click_orthogonal = accepted[:2]
    assert np.isclose(accepted[2], click_orthogonal)
    assert np.isclose(click_parallel, (5+4*second[0].real)/243)
    assert np.isclose(click_orthogonal, (2-2*second[0].real)/243)
    assert np.isclose(distinguishability**2 + overlap**2, 1)
    assert np.isclose(prob_heats_if_accepted, .75)
    best_wrong_heat = (1-overlap)/162
    wrong_heat = prob_heats_if_accepted*click_orthogonal
    assert wrong_heat >= best_wrong_heat-1e-12

    def rounded(value):
        return round(float(value), 10)

    return {"marker_overlap_magnitude": overlap, "relative_phase_rad": rounded(phase),
            "marker_trace_distance": rounded(distinguishability),
            "parallel_click": rounded(click_parallel), "orthogonal_click": rounded(click_orthogonal),
            "orthogonal_click_and_positive_heat": rounded(wrong_heat),
            "lower_bound_over_phases": rounded(best_wrong_heat)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    cases = [one_record(overlap, phase) for overlap, phase in
             [(1., 0.), (.8, 0.), (.8, np.pi/2), (0., 0.)]]
    payload = (json.dumps({"thermal_excited_population": .25, "cases": cases}, indent=2)+"\n").encode()
    path = HERE / "record_heat_results.json"
    if args.check or path.exists():
        assert path.read_bytes() == payload
    else:
        with path.open("xb") as out:
            out.write(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
