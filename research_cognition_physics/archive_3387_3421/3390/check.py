"""Gauge-fixed finite-cube Hessian and mixed matter/link responses."""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def cube_data(kappa, tree):
    edges = [(i, j) for i in range(8) for j in range(i + 1, 8)
             if (i ^ j).bit_count() == 1]
    chords = [e for e in edges if e not in tree]
    assert len(chords) == 5
    k = np.eye(8)
    for i, j in edges:
        k[i, j] = k[j, i] = -kappa
    g = np.linalg.inv(k)
    dk = np.zeros((5, 8, 8), dtype=complex)
    h = np.empty((5, 5))
    for e, (i, j) in enumerate(chords):
        dk[e, i, j] = -1j * kappa
        dk[e, j, i] = 1j * kappa
    for e, (i, j) in enumerate(chords):
        for f in range(5):
            contact = 2 * kappa * g[i, j] if e == f else 0
            h[e, f] = contact - np.trace(g @ dk[e] @ g @ dk[f]).real

    def chain(path):
        return np.array([sum(int((i, j) == bond) - int((j, i) == bond)
                             for i, j in zip(path, path[1:])) for bond in chords])

    p = chain(CFG["flux_P"])
    q = chain(CFG["flux_Q"])
    gap = np.linalg.eigvalsh(h)[0]
    assert gap > 0
    response_to_p = np.linalg.solve(h, p)
    bare = g[0, 7]
    dressed = []
    dg = np.array([-(g @ derivative @ g)[0, 7].imag for derivative in dk])
    for path in CFG["paths"]:
        gradient = dg - bare * chain(path)
        dressed.append(float(gradient @ response_to_p))
    assert math.isclose(dressed[1] - dressed[0], bare * (q @ response_to_p),
                        rel_tol=1e-10)
    return {"matter_between_corners": float(bare),
            "scaled_variance_P": float(p @ response_to_p),
            "scaled_covariance_PQ": float(q @ response_to_p),
            "scaled_mixed_path_responses": dressed}


def evaluate():
    # Two distinct trees test observables after a change of gauge coordinates.
    trees = [[(j & (j - 1), j) for j in range(1, 8)],
             [(7 - j, 7 - (j & (j - 1))) for j in range(1, 8)]]
    records = []
    for kappa in CFG["hoppings"]:
        first, second = [cube_data(kappa, tree) for tree in trees]
        for field in first:
            assert np.allclose(first[field], second[field], rtol=2e-11, atol=1e-12)
        # This pole refers to the flat homogeneous four-dimensional bulk.
        m0sq = 1 / kappa - 8
        rest = 2 * np.arcsinh(np.sqrt(m0sq) / 2)
        records.append({"kappa": kappa, **first, "bulk_rest_lattice_units": float(rest),
                        "bulk_E2_p2_slope": float(rest / np.sinh(rest))})
    return {"fixed_cube_then_many_copies": records}


def matches(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(matches(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(matches(x, y) for x, y in zip(a, b))
    return math.isclose(a, b, rel_tol=5e-11, abs_tol=1e-13)


if __name__ == "__main__":
    record = evaluate()
    target = HERE / "results.json"
    if "--check" in sys.argv:
        assert matches(record, json.loads(target.read_text(encoding="utf8")))
        print("Verified both gauge trees, two paths and mixed response.")
    else:
        target.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n",
                          encoding="utf8")
