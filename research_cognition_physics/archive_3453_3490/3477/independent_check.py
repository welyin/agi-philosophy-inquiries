"""Number-conserving role references on two overlapping real site swaps."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


def projector(vector):
    return np.outer(vector, vector.conj())


def generator():
    site = np.eye(3)
    swaps = (site[[1, 0, 2]], site[[0, 2, 1]])
    population = 3
    # Schwinger hopping in the basis |n, population-n>.
    link = [math.sqrt((n + 1) * (population - n)) / population
            for n in range(population)]
    x = np.diag(link, 1) + np.diag(link, -1)
    values, vectors = np.linalg.eigh(x)
    slow, fast = vectors[:, -2], vectors[:, -1]
    assert np.allclose(values[-2:], [1 / 3, 1])
    ff, ss = np.kron(fast, fast), np.kron(slow, slow)
    marginal = (projector(fast) + projector(slow)) / 2
    refs = {
        "common_Bell": projector((ff + ss) / math.sqrt(2)),
        "common_dephased": (projector(ff) + projector(ss)) / 2,
        "independent": np.kron(marginal, marginal),
    }
    for ref in refs.values():
        r = ref.reshape(4, 4, 4, 4)
        assert np.allclose(np.einsum("abcb->ac", r), marginal)
        assert np.allclose(np.einsum("abad->bd", r), marginal)
    h = np.kron(np.kron(x, np.eye(4)), swaps[0])
    h += np.kron(np.kron(np.eye(4), x), swaps[1])
    return swaps, x, h, ff, ss, refs


def analytic_transfer(t, a, b):
    # Standard representation orthogonal to the symmetric three-site state.
    radius = math.sqrt(a * a + b * b - a * b)
    amp = (np.exp(-1j * (a + b) * t) - math.cos(radius * t)
           + 1j * (a + b) * math.sin(radius * t) / radius) / 3
    return abs(amp) ** 2


def run():
    swaps, x, h, ff, ss, refs = generator()
    energies, frame = np.linalg.eigh(h)
    pos = projector(np.eye(3)[0])
    ref_swap = np.outer(ss, ff) + np.outer(ff, ss)
    ref_analyzer = (np.eye(16) - ref_swap) / 2
    initial = {name: np.kron(rho, pos) for name, rho in refs.items()}
    rows = []
    for t in (0, math.pi / 2, 3 * math.pi / 2, 6 * math.pi):
        evolution = (frame * np.exp(-1j * energies * t)) @ frame.T
        weights = np.array([1 / 3, 1 / 2, 1 / 6])
        frequencies = (2 / 3) * np.array([2., 1., -1.])
        coherence = np.dot(weights, np.exp(-1j * frequencies * t))
        common = (analytic_transfer(t, 1, 1) + analytic_transfer(t, 1/3, 1/3)) / 2
        mixed = analytic_transfer(t, 1, 1/3)
        outputs, data, ref_density = {}, {}, {}
        for name, start in initial.items():
            end = evolution @ start @ evolution.conj().T
            tensor = end.reshape(16, 3, 16, 3)
            ref_density[name] = r = np.einsum("apbp->ab", tensor)
            data[name] = mat = np.einsum("apar->pr", tensor)
            pair_coherence = 2 * (ff @ r @ ss)
            analyzer_work = np.trace((r - refs[name]) @ ref_analyzer).real
            h_work_on = np.trace(h @ start).real
            h_work_off = -np.trace(h @ end).real
            assert abs(h_work_on + h_work_off) < 4e-13
            assert abs(h_work_on - 2/3) < 4e-13
            predicted = (common + mixed)/2 if name == "independent" else common
            assert abs(mat[2, 2] - predicted) < 2e-13
            expected_coherence = coherence if name == "common_Bell" else 0
            assert abs(pair_coherence - expected_coherence) < 2e-13
            outputs[name] = {
                "site_probabilities": np.diag(mat).real.tolist(),
                "encoded_coherence_real_imag": [pair_coherence.real, pair_coherence.imag],
                "analyzer_net_mean_work_in_units_of_gap": float(analyzer_work),
                "interaction_on_work": float(h_work_on),
                "interaction_off_work": float(h_work_off),
                "matter_purity": float(np.trace(mat @ mat).real),
            }
        assert np.max(abs(data["common_Bell"] - data["common_dephased"])) < 2e-13
        conditional_distance = math.sqrt(sum(
            4 * weights[i] * weights[j] * math.sin((frequencies[i]-frequencies[j])*t/2)**2
            for i in range(3) for j in range(i)))
        rows.append({"t": t, "configurations": outputs,
                     "distance_between_matter_given_fast_and_slow": conditional_distance,
                     "mixed_rate_end_site_probability": float(mixed)})
    assert abs(rows[2]["configurations"]["common_Bell"]["analyzer_net_mean_work_in_units_of_gap"]
               - 2/3) < 2e-13
    assert rows[-1]["configurations"]["independent"]["site_probabilities"][2] > .20
    commutator = swaps[0] @ swaps[1] - swaps[1] @ swaps[0]
    return {"units": "hbar=J1=J2=1; one data particle; three role quanta on each edge",
            "Hilbert_dimension_at_fixed_numbers": len(h),
            "matter_swap_commutator_norm": float(np.linalg.norm(commutator, 2)),
            "role_X_spectrum": np.linalg.eigvalsh(x).tolist(),
            "rows": rows}


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, (float, int)):
        return math.isclose(a, b, rel_tol=2e-10, abs_tol=2e-11)
    return a == b


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    out = Path(__file__).with_name("independent_results.json")
    computed = run()
    if cli.parse_args().check:
        assert same(computed, json.loads(out.read_text(encoding="utf-8")))
        print("3477 independent check passed")
    else:
        out.write_text(json.dumps(computed, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
