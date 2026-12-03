"""Physical four-bit gate, true heat receipts, and the later local signal at B."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
DATA = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
I = np.eye(2)
X = np.array([[0., 1.], [1., 0.]])
Z = np.diag([1., -1.])


def product(*ops):
    result = np.eye(1)
    for op in ops:
        result = np.kron(result, op)
    return result


def evolve(h, duration):
    vals, vecs = np.linalg.eigh(h)
    return (vecs * np.exp(-1j * duration * vals)) @ vecs.conj().T


def born(obs, state):
    return float(np.trace(obs @ state).real)


def clean(value):
    if abs(value) < 1e-12:
        return 0.0
    return float(f"{value:.12g}")


def run_case(u, p, seam, heat_h, thermal, message_flip, receiver_x, rhs):
    basis = list(itertools.product(range(2), repeat=4))
    projections = [(np.eye(16) + (-1)**k * thermal) / 2 for k in range(2)]
    raw = np.zeros((16, 16))
    for i, (a, c, b, t) in enumerate(basis):
        if a == c:
            raw[i, i] = 0.5 * ([1 - u, u][a ^ b]) * ([1 - p, p][t])
    angles = [0., np.pi / 4, np.pi / 2]
    local_rotation = evolve(receiver_x, np.pi / 4)
    success_by_heat = {q: 0. for q in [-1, 0, 1]}
    probabilities = {q: 0. for q in [-1, 0, 1]}
    message_means = np.zeros(2)
    work = np.zeros((2, 2))
    off_diagonal_signal = np.zeros(2)
    finite_hit = 0.
    duration = .01
    finite_receiver = evolve(duration * seam + np.pi * receiver_x / 4, 1.)
    finite_senders = [
        evolve(duration * seam + m * np.pi * (
            product(X, I, I, I) + product(I, X, I, I)) / 2, 1.)
        for m in range(2)
    ]
    waiting = evolve(seam, np.pi / 2)
    for start, ps in enumerate(projections):
        heated = heat_h @ (ps @ raw @ ps) @ heat_h.conj().T
        for stop, pf in enumerate(projections):
            state = pf @ heated @ pf
            q = stop - start
            probabilities[q] += np.trace(state).real
            for m, writer in enumerate([np.eye(16), message_flip]):
                finite = waiting @ finite_receiver @ finite_senders[m]
                finite_state = finite @ state @ finite.conj().T
                finite_hit += (np.trace(state).real -
                               (-1)**m * born(receiver_x, finite_state)) / 4
                written = writer @ state @ writer.T
                tilted = local_rotation @ written @ local_rotation.conj().T
                work[m, 0] += born(seam, written - state)
                work[m, 1] += born(seam, tilted - written)
                for angle in angles:
                    prop = evolve(seam, angle)
                    final = prop @ tilted @ prop.conj().T
                    raw_x = born(receiver_x, final)
                    if angle == angles[-1]:
                        message_means[m] += raw_x
                        weight = np.trace(state).real
                        success_by_heat[q] += (weight - (-1)**m * raw_x) / 4
                    if angle == 0:
                        off_diagonal_signal[m] += raw_x
    new_u = 0.5 * (p + u)
    corr = 1 - 2 * new_u
    assert np.allclose(message_means, [-corr, corr])
    assert np.allclose(off_diagonal_signal, [0, 0])
    assert np.allclose(work, [[0., corr / 2], [corr, -corr / 2]])
    assert np.allclose([probabilities[q] for q in [-1, 0, 1]], rhs)
    assert np.allclose([success_by_heat[q] for q in [-1, 0, 1]],
                       [0., (1-u)*(1-.5*p), .5*u*(1-p)])
    assert abs(finite_hit - sum(success_by_heat.values())) <= duration
    net = probabilities[1] - probabilities[-1]
    assert np.isclose(u + work[0].sum() - .5, net)
    assert np.isclose(u + work[1].sum() - .5, net)
    return {
        "heat_minus_zero_plus": [clean(probabilities[q]) for q in [-1, 0, 1]],
        "same_trial_correct_message_and_heat_minus_zero_plus": [
            clean(success_by_heat[q]) for q in [-1, 0, 1]],
        "all_start_message_hit": clean(sum(success_by_heat.values())),
        "message_hit_with_two_finite_local_pulses_eps_duration_over_hbar_point01": clean(finite_hit),
        "conditional_receiver_X_for_message_0_1": [clean(x) for x in message_means],
        "net_recipient_heat_over_gap": clean(net), "initial_contact_work_over_gap": clean(u),
        "sender_and_receiver_turn_work_for_messages_0_1": [
            [clean(v) for v in row] for row in work],
        "mean_detach_work_over_gap": -0.5,
    }


def compute():
    ai, aj = product(Z, I, I, I), product(I, Z, I, I)
    bz, tz = product(I, I, Z, I), product(I, I, I, Z)
    bx, tx = product(I, I, X, I), product(I, I, I, X)
    code = (np.eye(16) + ai @ aj) / 2
    seam = (2 * np.eye(16) - ai @ bz - aj @ bz) / 4
    bare = seam + (np.eye(16) - tz) / 2
    g = 1 / math.sqrt(15)
    heat = evolve(bare + g * bx @ tx, np.pi / (4 * g))
    assert np.linalg.norm((heat @ bare - bare @ heat) @ code) < 1e-12
    assert np.linalg.norm(heat @ code - code @ heat) < 1e-12
    assert np.linalg.norm((heat @ bare - bare @ heat) @ (np.eye(16) - code)) > 0.01
    # Same physical unitary in the two logical z sectors, up to numerical roundoff.
    mapped = [[8*z + 4*z + 2*(z ^ r) + t for r in range(2) for t in range(2)]
              for z in range(2)]
    assert np.allclose(heat[np.ix_(mapped[0], mapped[0])],
                       heat[np.ix_(mapped[1], mapped[1])])
    writer = product(X, X, I, I)
    p = DATA["temperature_excited_probability"]
    common = run_case(0, p, seam, heat, tz, writer, bx, [1/8, 7/8, 0])
    separate = run_case(0.5, p, seam, heat, tz, writer, bx, [1/16, 3/4, 3/16])
    return {
        "logical_gap_in_original_bond_costs": 2,
        "thermal_on_energy_gap_time": clean(np.pi / (4 * g)),
        "maximum_intermediate_off_resonant_transfer_probability": "1/16",
        "old_thermal_gap_matched_using_two_physical_links": True,
        "common_fair_record": common,
        "independent_fair_records": separate,
        "cut_seam_local_message_hit": 0.5,
        "single_exposure_message_hit_difference": 0.25,
        "off_resonant_terminal_error_bound_at_calibration_example": clean(.26**2 * .01**2),
        "two_short_local_control_slots_endpoint_trace_distance_budget": 0.01,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = json.dumps(compute(), ensure_ascii=False, indent=2) + "\n"
    target = HERE / "results.json"
    if args.check:
        assert target.read_text(encoding="utf-8") == text
    else:
        target.write_text(text, encoding="utf-8")
    print("2585 primary OK", hashlib.sha256(text.encode()).hexdigest()[:12])
