"""Sharp three-flavor purity restrictions with unobserved vector-current handedness."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def computed_purities(left, right):
    norms = [np.vdot(a, a).real for a in (left, right)]
    weight = sum(norms)
    raw = sum(np.outer(a.ravel(order="F"), a.ravel(order="F").conj())
              for a in (left, right))
    joint = raw / weight
    # Partial tracing the vectorized amplitude leaves its squared operators.
    source = sum(a.conj().T @ a for a in (left, right)).T / weight
    receiver = sum(a @ a.conj().T for a in (left, right)) / weight
    tensor = joint.reshape(3, 3, 3, 3)
    assert np.allclose(source, np.trace(tensor, axis1=1, axis2=3))
    assert np.allclose(receiver, np.trace(tensor, axis1=0, axis2=2))
    return [float(np.trace(x @ x).real) for x in (source, receiver, joint)]


def realized(alpha, beta, angle):
    basis = np.eye(3)
    source = math.sqrt(alpha) * basis[0] + math.sqrt(1 - alpha) * basis[2]
    receiver = math.sqrt(beta) * basis[0] + math.sqrt(1 - beta) * basis[2]
    left = np.outer(receiver, source.conj())
    c, s = math.cos(angle), math.sin(angle)
    right = np.array([[c, -s, 0], [s, c, 0], [0, 0, 0]])
    got = computed_purities(left, right)
    wanted = [(3 + 2*alpha)/9, (3 + 2*beta)/9,
              (5 + 2*alpha*beta*c**2)/9]
    assert np.allclose(got, wanted)
    return got


def orthogonal_frame(rng):
    mat = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    return np.linalg.qr(mat)[0]


def run(config):
    rng = np.random.default_rng(config["seed"])
    for _ in range(config["random_trials"]):
        l = orthogonal_frame(rng)[:, :1] @ orthogonal_frame(rng)[:, :1].conj().T
        r = orthogonal_frame(rng)[:, :2] @ orthogonal_frame(rng)[:, :2].conj().T
        pi, po, joint = computed_purities(l, r)
        a, b = (9*pi - 3)/2, (9*po - 3)/2
        assert 5/9 - 1e-12 <= joint <= (5 + 2*a*b)/9 + 1e-12
    cases = [realized(row["input_overlap"], row["output_overlap"], row["relative_angle"])
             for row in config["examples"]]
    d = config["roles"]
    pos = np.arange(d)
    unitary = np.exp(2j * np.pi * np.outer(pos, pos)/d)/np.sqrt(d)
    p = np.diag([1, 0, 0])
    l, r = unitary @ p, unitary @ (np.eye(d) - p)
    assert np.allclose(abs(l)**2 + abs(r)**2, abs(unitary)**2)
    split = computed_purities(l, r)
    uniform = computed_purities(unitary, np.zeros_like(unitary))
    assert np.allclose(split, [1/3, 1/3, 5/9]) and np.allclose(uniform, [1/3, 1/3, 1])
    # A deliberately correlated pair of source records fakes a unit global SWAP.
    independent_swap = split[-1]
    same_flag_swap = sum(np.vdot(k, k).real/d for k in (l, r))
    assert math.isclose(same_flag_swap, 1.0)
    measured = config["test_error"]
    err = measured["absolute_margin"]
    upper_overlaps = [min(1, max(0, (9*(measured[key] + err) - 3)/2))
                      for key in ("input_purity", "output_purity")]
    mixed_upper = (5 + 2*np.prod(upper_overlaps))/9
    threshold_cleared = bool(measured["joint_purity_lower"] > mixed_upper)
    # The same measurements must also be compatible with whatever class is claimed.
    both_single_margins_fit = all(abs(measured[key] - 1/3) <= err
                                  for key in ("input_purity", "output_purity"))
    assert threshold_cleared and not both_single_margins_fit
    return {"endpoint_purities": np.round(cases, 9).tolist(),
            "all_basis_rates_identical": True,
            "unseen_mixed_sector": np.round(split, 9).tolist(),
            "all_one_handed_sector": np.round(uniform, 9).tolist(),
            "independent_and_shared_flag_swap": np.round([independent_swap, same_flag_swap], 9).tolist(),
            "synthetic_mixed_model_upper": round(float(mixed_upper), 9),
            "example_excludes_both_exact_classes": threshold_cleared and not both_single_margins_fit}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    config = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    data = (json.dumps(run(config), indent=2) + "\n").encode()
    target = HERE / "results.json"
    if args.check:
        assert data == target.read_bytes()
    else:
        target.write_bytes(data)
    print("2565 main", hashlib.sha256(data).hexdigest()[:12])
