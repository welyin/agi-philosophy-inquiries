"""Finite open cube. Run directly to record results or with --check to compare."""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def face_loops():
    faces = [{x for x in range(8) if (x >> axis) & 1 == side}
             for axis in range(3) for side in range(2)]
    edges = [(x, y) for x in range(8) for y in range(x) if (x ^ y).bit_count() == 1]
    boundaries = [{edge for edge in edges if set(edge) <= face} for face in faces]
    loops = []
    for bits in itertools.product((0, 1), repeat=6):
        if bits[0]:
            continue  # Complement has the same cosine.
        boundary = set()
        for take, face in zip(bits, boundaries):
            if take:
                boundary ^= face
        if len(boundary) == 6:
            loops.append(np.array(bits, dtype=int))
    assert len(loops) == 16
    return edges, loops


def fourier_moment(charges, beta, cutoff):
    # Integer Bessel series with a factorial tail, not oscillating quadrature.
    def bessel(order):
        order = abs(int(order))
        term = (beta / 2) ** order / math.factorial(order)
        value = term
        for j in range(1, 80):
            term *= (beta / 2) ** 2 / (j * (j + order))
            value += term
        return value

    tables = [bessel(k) for k in range(cutoff + 4)]
    return math.fsum(math.prod(tables[abs(n + int(q))] for q in charges)
                     for n in range(-cutoff, cutoff + 1))


def evaluate():
    beta = CONFIG["wilson_beta"]
    assert beta == 2
    cutoff = CONFIG["fourier_cutoff"]
    edges, loops = face_loops()
    directed = edges + [(y, x) for x, y in edges]
    step = np.array([[int(y == a and x != b) for a, b in directed] for x, y in directed])
    power = np.eye(len(directed), dtype=np.int64)
    counts = {}
    for length in range(1, 17):
        power = power @ step
        if length % 2 == 0:
            counts[length] = int(np.trace(power))
    assert counts[4] == 6 * 8 and counts[6] == len(loops) * 12
    zero = np.zeros(6, dtype=int)
    z = fourier_moment(zero, beta, cutoff)
    def moment(vector):
        return fourier_moment(vector, beta, cutoff) / z

    plus, minus = zero.copy(), zero.copy()
    plus[:2] = [1, 1]
    minus[:2] = [1, -1]
    # Both read heads point in the same physical direction.
    def paired_flux(offset):
        return (moment(offset + plus) + moment(offset - plus)
                - moment(offset + minus) - moment(offset - minus)) / 4

    baseline = paired_flux(zero)
    derivative = math.fsum(paired_flux(q) - baseline * moment(q) for q in loops)
    values = []
    for denominator in CONFIG["inverse_nonbacktracking_hops"]:
        u = 1 / denominator
        copies = denominator ** 4
        kappa = u / (1 + 2 * u * u)
        a6 = copies * counts[6] * u ** 6 / 6
        atail = copies * math.fsum(counts[n] * u ** n / n for n in range(8, 17, 2))
        atail += 24 * copies * (2 * u) ** 18 / (18 * (1 - (2 * u) ** 2))
        estimate = baseline + 2 * copies * u ** 6 * derivative
        # Taylor remainder for the length-six tilt and TV for the remaining action.
        error = a6 ** 2 + 2 * math.tanh(atail / 2) + 1e-11
        values.append({"copies": copies, "kappa": kappa, "u": u,
                       "wilson_value": baseline, "six_step_prediction": estimate,
                       "certified_interval": [estimate - error, estimate + error],
                       "six_step_action_bound": a6, "longer_action_bound": atail})
    return {"six_step_cosine_covariance": derivative, "wilson_opposing_face_readout": baseline,
            "trace_nonbacktracking": counts, "cube": values}


def match(x, y):
    if isinstance(x, dict):
        return set(x) == set(y) and all(match(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(match(a, b) for a, b in zip(x, y))
    return math.isclose(x, y, rel_tol=2e-12, abs_tol=5e-14)


if __name__ == "__main__":
    results = json.loads(json.dumps(evaluate()))
    target = HERE / "results.json"
    if "--check" in sys.argv:
        assert match(results, json.loads(target.read_text(encoding="utf8")))
        assert results["cube"][-1]["certified_interval"][0] > 0
        print("Verified complete finite-volume cube response.")
    else:
        target.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                          encoding="utf8")
