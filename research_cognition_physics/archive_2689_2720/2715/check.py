"""Recompute the labelled, single-axis delivery experiment with NumPy."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


EYE = np.eye(2, dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.diag([1, 1j])
ZERO = np.array([1, 0], dtype=complex)


def projector(v):
    return np.outer(v, v.conj())


SEEDS = [H @ ZERO, S @ H @ ZERO, ZERO]
LABELS = [projector(v) for v in SEEDS]
AXES = [2 * p - EYE for p in LABELS]
WEIGHTS = [0.5, 0.25, 0.25]


class Source:
    """Only expose() is called by the real driver."""
    def __init__(self, hidden_rate):
        self.__rate = hidden_rate

    def expose(self, signed_time):
        arg = signed_time * self.__rate
        return np.diag(np.exp([1j * arg, -1j * arg]))


@dataclass(frozen=True)
class Entry:
    handle: Source
    label: int
    time: float


def scale(word, gain):
    return [Entry(entry.handle, entry.label, gain * entry.time) for entry in word]


def meet(left, right):
    return scale(left, 0.5) + scale(right, 0.5)


def known_contrast(label, rho):
    return float(2 * np.trace(LABELS[label] @ rho).real - 1)


def ramsey(word, rho, phase=0.0):
    path = H @ ZERO
    for entry in word:
        time = entry.time * known_contrast(entry.label, rho)
        path = entry.handle.expose(time) @ path
    # The plus port receives the left arm with calibrated Ramsey phase.
    path = H @ (np.diag([np.exp(1j * phase), 1]) @ path)
    return np.abs(path) ** 2


def redirect(word, unitary):
    result = []
    for entry in word:
        new_axis = unitary @ AXES[entry.label] @ unitary.conj().T
        for label, axis in enumerate(AXES):
            coefficient = float(np.trace(axis @ new_axis).real / 2)
            result.append(Entry(entry.handle, label, coefficient * entry.time))
    return result


def prediction(word, rates):
    # Witness/oracle for checking; never called by physical delivery code.
    return sum((rates[e.handle] * e.time * AXES[e.label] for e in word),
               start=np.zeros_like(EYE))


def pure(rng, n):
    v = rng.normal(size=n) + 1j * rng.normal(size=n)
    return v / np.linalg.norm(v)


def distance(a, b):
    return float(np.linalg.norm(a - b, ord=2))


def near(a, b, limit=2e-12):
    error = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    assert error < limit, (error, limit)
    return error


def distribution_to_cargo(probs, original):
    # The two qutrits have 0,1 for cargo, 2 for an empty slot.
    isometries = []
    for destination in (0, 1):
        shift = np.zeros((9, 2), dtype=complex)
        for atom in (0, 1):
            index = 3 * atom + 2 if destination == 0 else 6 + atom
            shift[index, atom] = 1
        isometries.append(np.kron(shift, EYE))
    return [(prob, shift @ original @ shift.conj().T, shift)
            for prob, shift in zip(probs, isometries)]


def actual_direction(word, probe_ref):
    probability = 0.0
    trace_total = 0.0
    post = np.zeros_like(probe_ref)
    active = 0
    for i, weight in enumerate(WEIGHTS):
        probs = ramsey(word, LABELS[i], -np.pi / 2)
        for flag, flag_prob in enumerate(probs):
            for outcome, sign in enumerate((1, -1)):
                projector_i = (EYE + sign * AXES[i]) / 2
                op = np.kron(projector_i, EYE)
                state = weight * flag_prob * (op @ probe_ref @ op.conj().T)
                trace_total += float(np.trace(state).real)
                if outcome == flag:
                    post += state
                    probability += float(np.trace(state).real)
                active += 1
    near(trace_total, 1)
    near(np.trace(post), probability)
    return probability, active


def round_number(x):
    return round(float(x), 10)


def run():
    rng = np.random.default_rng(2715)
    base = Source(0.39)
    other = Source(-0.277)
    newcomer = Source(0.176)
    later_ref = Source(-0.513)
    rates = {base: 0.39, other: -0.277, newcomer: 0.176, later_ref: -0.513}
    gram = np.array([[np.trace(x @ y).real for y in AXES] for x in AXES])
    near(gram, 2 * np.eye(3))
    rows = []
    depths = []
    errors = []
    w = [Entry(base, 0, 0.9), Entry(other, 2, 0.72), Entry(base, 1, -0.65)]
    v = [Entry(other, 0, -0.81), Entry(base, 0, -0.61)]
    new = [Entry(newcomer, 0, -0.3), Entry(newcomer, 1, 0.77)]
    d = [Entry(later_ref, 2, 0.39), Entry(later_ref, 1, -0.23)]
    # Irregular tree: merge two old words, then a newcomer, then old reference.
    t1 = meet(w, v)
    t2 = meet(new, t1)
    t3 = meet(t2, d)
    for z in (w, t1, t2, t3):
        depths.append(len(z))
    expected = (prediction(w, rates) + prediction(v, rates)) / 8
    expected += prediction(new, rates) / 4 + prediction(d, rates) / 2
    errors.append(near(prediction(t3, rates), expected))
    control_angle = 0.381
    rot = np.cos(control_angle) * EYE - 1j * np.sin(control_angle) * (
        AXES[0] + AXES[1]) / np.sqrt(2)
    q = projector(pure(rng, 2))
    query_list = [*LABELS, q, (q + EYE / 2) / 2, EYE / 2]
    for _ in range(37):
        query_list.append(projector(pure(rng, 2)))
    for rho in query_list:
        phase = float(rng.uniform(-3.1, 3.1))
        observed = ramsey(t3, rho, phase)
        predicted = (1 + np.cos(2 * np.trace(expected @ rho).real + phase)) / 2
        errors.append(near(observed, [predicted, 1 - predicted]))
        old = ramsey(t3 + d, rho, phase)
        new_business = redirect(t3, rot) + w
        question = redirect(d, rot) + scale(w, -1)
        actual = ramsey(new_business + question, rot @ rho @ rot.conj().T, phase)
        errors.append(near(old, actual))
        errors.append(near(ramsey(w + scale(w, -1), rho, phase), ramsey([], rho, phase)))
        errors.append(near(ramsey(meet(w, v), rho, phase), ramsey(meet(v, w), rho, phase)))
    # Complete normalized cargo including entangled old partner and empty recipient.
    cargo = projector(pure(rng, 4))
    flags = ramsey(t3 + d, q, -np.pi / 2)
    delivered = distribution_to_cargo(flags, cargo)
    errors.append(near(sum(p * np.trace(state).real for p, state, _ in delivered), 1))
    for p, state, shift in delivered:
        errors.append(near(shift.conj().T @ state @ shift, cargo))
    errors.append(near(delivered[0][2].conj().T @ delivered[1][2], np.zeros((4, 4))))
    # Construct norm-saturating actual questions for both metric regimes.
    for gain in (0.82, 12.5):
        left, right = scale(w, gain), v
        a, b = prediction(left, rates), prediction(right, rates)
        spectra, ev = np.linalg.eigh(a - b)
        r = spectra[-1]
        wanted = min(r, np.pi / 2)
        w_plus = (1 + wanted / r) / 2
        rho = projector(np.sqrt(w_plus) * ev[:, 1] + np.sqrt(1 - w_plus) * ev[:, 0])
        optimal_phase = np.pi / 2 - np.trace((a + b) @ rho).real
        one = ramsey(left, rho, optimal_phase)[0]
        two = ramsey(right, rho, optimal_phase)[0]
        difference = abs(one - two)
        errors.append(near(difference, np.sin(wanted)))
        rows.append({"r": round_number(r), "distance": round_number(difference)})
    coord = []
    for t in (0.0, 0.23, 0.5, 0.79, 1.0):
        current = scale(w, 1 - t / 2)
        radius = np.linalg.norm(prediction(current, rates), ord=2)
        coord.append([t, round_number(np.sin(radius))])
    assert all(x[1] > y[1] for x, y in zip(coord, coord[1:]))
    # New unknown probe + partner: explicit instrument including all twelve flags.
    probe_ref = projector(pure(rng, 4))
    read, micro = actual_direction(t3, probe_ref)
    a = prediction(t3, rates)
    effect = EYE / 2
    for i, weight in enumerate(WEIGHTS):
        h = np.trace(a @ LABELS[i]).real
        effect = effect + weight * np.sin(2 * h) * AXES[i] / 2
    errors.append(near(read, np.trace(np.kron(effect, EYE) @ probe_ref).real))
    opp = np.linalg.norm(2 * effect - EYE, ord=2)
    assert opp > 0.02
    # Order discrepancy with the same actual later Z delivery.
    original = [Entry(base, 0, 1)]
    hs = redirect(redirect(original, S), H)
    sh = redirect(redirect(original, H), S)
    order = [ramsey(z, LABELS[2], -np.pi / 2)[0] for z in (hs, sh)]
    errors.append(near(order, [0.5, (1 + np.sin(2 * rates[base])) / 2]))
    return {
        "round": 2715,
        "experiment": "labelled known qubit questions, sequential common-axis pulses, named cargo",
        "source_handles": 4,
        "single_nonzero_source_tag_gram": np.around(gram, 8).tolist(),
        "future_known_queries": len(query_list),
        "irregular_tree_primitive_exposures": depths,
        "delivery_flags_with_entangled_cargo": [round_number(x) for x in flags],
        "realized_task_distance": rows,
        "coordination_t_and_measured_budget": coord,
        "public_unknown_probe_branches": micro,
        "public_unknown_probe_agreement": round_number(read),
        "opposite_effect_difference_norm": round_number(opp),
        "anchor_order_H_after_S_vs_S_after_H": [round_number(x) for x in order],
        "matrix_equalities_checked": len(errors),
        "all_matrix_errors_below_2e_minus_12": bool(max(errors) < 2e-12),
        "status": "finite holdouts, the general claim is analytic"
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = Path(__file__).with_name("results.json")
    payload = json.dumps(run(), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if target.read_text(encoding="utf-8") != payload:
            raise SystemExit("saved results differ")
    else:
        target.write_text(payload, encoding="utf-8", newline="\n")
    print("2715 results verified" if args.check else "2715 results written")
