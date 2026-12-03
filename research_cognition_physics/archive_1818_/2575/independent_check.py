"""Check two complementary three-site receivers on the original six-site determinant."""
import argparse
import hashlib
import json
from itertools import combinations, permutations
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
TRIPLES = list(combinations(range(6), 3))
INDEX = {indices: n for n, indices in enumerate(TRIPLES)}


def parity(word):
    inversions = sum(a > b for i, a in enumerate(word) for b in word[i + 1:])
    return (-1) ** inversions


def source_amplitudes():
    # Map all 720 ordered amplitudes to the normalized, antisymmetric bins.
    coeff = np.zeros((20, 20))
    for word in permutations(range(6)):
        left, right = word[:3], word[3:]
        i = INDEX[tuple(sorted(left))]
        j = INDEX[tuple(sorted(right))]
        coeff[i, j] += parity(word) * parity(left) * parity(right) / (np.sqrt(720) * 6)
    assert np.allclose(coeff @ coeff.T, np.eye(20) / 20)
    return coeff


def wedge(columns):
    return np.array([np.linalg.det(columns[list(rows), :]) for rows in TRIPLES])


def graph_receiver(stretches):
    columns = []
    for z in (0, 1, -1):
        columns.append(wedge(np.vstack((np.eye(3), z * np.diag(stretches)))))
    columns.append(wedge(np.vstack((np.zeros((3, 3)), np.eye(3)))))
    basis, _ = np.linalg.qr(np.column_stack(columns))
    return basis @ basis.conj().T


def rates(effect, source):
    # Born contraction uses E.T for the second physical receiver.
    dual = 20 * source @ effect.T @ source.conj().T
    p_one = np.trace(effect).real / 20
    p_both = np.vdot(source, effect @ source @ effect.T).real
    fuzz = np.trace(effect - effect @ effect).real
    mismatch = np.linalg.norm(effect - dual) ** 2 / 2
    assert abs(20 * (p_one - p_both) - fuzz - mismatch) < 5e-12
    return p_one, p_both, fuzz, mismatch


def clean(value):
    value = round(float(value), 11)
    return value if value else 0.0


def calculate():
    source = source_amplitudes()
    examples = []
    for s in ([1, 1, 1], [0.5, 1, 2], [1, 1, 4], [1, 2, 4]):
        effect = graph_receiver(s)
        one, both, fuzz, mismatch = rates(effect, source)
        gamma = 3 / (np.linalg.norm(s) * np.linalg.norm(np.reciprocal(np.array(s, float))))
        assert np.isclose(both / one, (1 + gamma ** 2) / 2)
        k = max(s) / min(s)
        assert gamma <= 3 / (1 + k + 1 / k) + 1e-12
        examples.append(dict(stretches=list(s), single=clean(one), double=clean(both),
                             conditional_double=clean(both / one), mismatch=clean(mismatch)))
    special = [(0, 1, 2), (3, 4, 5), (0, 1, 3), (2, 4, 5)]
    other = np.diag([float(t in special) for t in TRIPLES])
    assert np.allclose(rates(other, source)[:2], [0.2, 0.2])
    for z in (0.0, 1.0, 2j):
        m = np.eye(6, dtype=complex)[:, :3].copy()
        m[3, 2] = z
        w = wedge(m)
        assert np.allclose(other @ w, w)
    rng = np.random.default_rng(147)
    basis, _ = np.linalg.qr(rng.normal(size=(20, 20)) + 1j * rng.normal(size=(20, 20)))
    soft = (basis * np.linspace(0.0, 0.4, 20)) @ basis.conj().T
    soft_rates = rates(soft, source)
    assert abs(soft_rates[0] - 0.2) < 1e-12 and soft_rates[1] < soft_rates[0]
    # If the conditional coincidence is at least this fraction, bound physical anisotropy.
    p_cond = 0.99
    bound = 3 / np.sqrt(2 * p_cond - 1) - 1
    max_k = (bound + np.sqrt(bound ** 2 - 4)) / 2
    extremal = graph_receiver([1, np.sqrt(max_k), max_k])
    one, both, _, _ = rates(extremal, source)
    assert abs(both / one - p_cond) < 2e-13
    return dict(original_ordered_amplitudes=720, graph_stretches=examples,
                accepted_plane_line_counterexample_single_and_double=[0.2, 0.2],
                soft_effect_single_double_fuzz_mismatch=list(map(clean, soft_rates)),
                conditional_floor=p_cond, sharp_stretch_ratio_upper=clean(max_k))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    raw = json.dumps(calculate(), indent=2, sort_keys=True) + "\n"
    target = HERE / "independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != raw:
            raise SystemExit("Independent results differ.")
    else:
        with target.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(raw)
    print("2575 independent", hashlib.sha256(raw.encode()).hexdigest()[:12])
