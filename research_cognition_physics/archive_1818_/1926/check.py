"""From actual four-colour wavefunctions to the two measured receiver heat distributions."""
import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BITS = list(product(range(2), repeat=2))


def input_probabilities(phases):
    d = 3
    f = np.eye(d) / math.sqrt(d)
    g = np.diag(np.exp(1j * np.asarray(phases))) / math.sqrt(d)
    # Address ordering: positive material a,b, then the two conjugate spectators.
    state = np.einsum("ik,jl->ijkl", f, g).reshape(d*d, d*d)
    swap = np.eye(d*d).reshape(d, d, d, d).transpose(1, 0, 2, 3).reshape(d*d, d*d)
    projectors = [(np.eye(d*d) + sign * swap) / 2 for sign in (1, -1)]
    assert [round(np.trace(p)) for p in projectors] == [6, 3]
    probabilities = np.array([[np.linalg.norm(px @ state @ py.T)**2 for py in projectors]
                              for px in projectors])
    c = abs(np.vdot(f, g))**2
    assert np.allclose(probabilities.sum(axis=0), [2/3, 1/3])
    assert np.isclose(probabilities[1, 1], (1/3 + c) / 4)
    return c, probabilities


def heat_law(material, bath, switches, gaps):
    distribution = np.zeros((3, 3))
    for x, y, on in product(BITS, repeat=3):
        weight = material[x] * bath[y] * math.prod(
            s if bit else 1-s for s, bit in zip(switches, on))
        receiver_out = tuple(xi if open_ else yi for xi, yi, open_ in zip(x, y, on))
        material_out = tuple(yi if open_ else xi for xi, yi, open_ in zip(x, y, on))
        assert all(x[i] + y[i] == receiver_out[i] + material_out[i] for i in range(2))
        change = tuple(last - first for last, first in zip(receiver_out, y))
        distribution[change[0]+1, change[1]+1] += weight
    assert np.isclose(distribution.sum(), 1.0) and distribution.min() >= -1e-13
    labels = np.arange(-1, 2)
    means = [gaps[0] * (labels @ distribution.sum(axis=1)),
             gaps[1] * (labels @ distribution.sum(axis=0))]
    product_mean = math.prod(gaps) * (labels @ distribution @ labels)
    return distribution, means, product_mean - math.prod(means)


def calculate():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    s, gaps = cfg["contact_probabilities"], cfg["parity_gaps"]
    r = 3 / (6 * cfg["beta_gap_log_argument"] + 3)
    independent = np.outer([1-r, r], [1-r, r])
    examples = []
    signature = []
    for phases in [[0, 0, 0], [0, 2*math.pi/3, -2*math.pi/3], [0, 0, math.acos(-.44)]]:
        c, pair = input_probabilities(phases)
        distribution, mean, covariance = heat_law(pair, independent, s, gaps)
        expected = math.prod(s) * math.prod(gaps) * (c - 1/9)/4
        assert np.isclose(covariance, expected)
        assert np.allclose(mean, [si*di*(1/3-r) for si, di in zip(s, gaps)])
        signature.append((distribution, covariance))
        examples.append({"overlap_squared": round(c, 10), "receiver_mean": np.round(mean, 10).tolist(),
                         "heat_covariance": round(covariance, 10),
                         "both_receivers_gained_one": round(distribution[2, 2], 10)})
    p, q = signature[0][0], signature[1][0]
    assert np.allclose(p.sum(axis=1), q.sum(axis=1)) and np.allclose(p.sum(axis=0), q.sum(axis=0))
    err = cfg["two_simple_alternatives_error"]
    half_gap = (signature[0][1] - signature[1][1])/2
    shots = math.ceil(2 * math.log(2/err)/half_gap**2)
    t = cfg["correlated_bath_excitation_covariance"]
    bath = independent + t * np.array([[1, -1], [-1, 1]])
    assert np.allclose(bath.sum(axis=0), independent.sum(axis=0))
    _, pair = input_probabilities([0, 2*math.pi/3, -2*math.pi/3])
    spoof, mean, covariance = heat_law(pair, bath, s, gaps)
    assert np.isclose(covariance, signature[2][1])
    assert not np.allclose(spoof, signature[2][0])
    return {"examples": examples, "independent_simple_trials_for_1pct_error": shots,
            "correlated_bath_and_c0_same_covariance_as_c036": round(covariance, 10),
            "double_positive_receipt_with_correlated_bath": round(spoof[2, 2], 10),
            "receiver_gap_unit": 1, "thermal_receiver_excitation_probability": r}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    output = json.dumps(result, indent=2) + "\n"
    target = HERE / "results.json"
    if args.check:
        assert json.loads(target.read_text(encoding="utf8")) == result
    else:
        target.write_text(output, encoding="utf8")
    print("1926 main", hashlib.sha256(output.encode()).hexdigest()[:12])
