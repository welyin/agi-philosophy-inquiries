"""Independent three-material purity test and a two-copy symmetric block calculation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def unit_pair(overlap):
    return np.array([1., 0.]), np.array([overlap, np.sqrt(1 - overlap**2)])


def purity_trial(c, d):
    x, y = unit_pair(c)
    a, b = unit_pair(d)
    e, f = unit_pair(c/d)
    target = np.column_stack([np.kron(a, e), np.kron(b, f)])
    isometry = np.linalg.solve(np.column_stack([x, y]).T, target.T).T
    assert np.allclose(isometry.T @ isometry, np.eye(2))
    z = (x+y)/np.linalg.norm(x+y)
    state = (isometry @ z).reshape(2, 2)
    reduced = state @ state.T
    entropy = 1-np.trace(reduced @ reduced)
    expected = 2*(1-d*d)*(1-(c/d)**2)/(2+2*c)**2
    assert abs(entropy-expected) < 1e-12
    return float(entropy)


def symmetric_test(x, y, choice):
    d = len(x)
    c = float(np.dot(x, y))
    data = np.outer(x, y)
    pos = (data+data.T)/2
    neg = (data-data.T)/2
    red = pos @ pos.T
    weight = np.linalg.norm(neg.ravel())**2
    output = red + weight*np.outer(choice, choice.conj())
    vals = np.linalg.eigvalsh(red)
    expected = np.array([0.]*(d-2)+[(1-c)**2/4, (1+c)**2/4])
    assert np.allclose(vals, expected)
    assert np.isclose(np.trace(output), 1)
    floor = (1-c)**2/4
    return float(1-np.linalg.eigvalsh(output)[-1]-floor)


def run():
    rng = np.random.default_rng(2690)
    max_entropy, min_gap, equality_err = 0., 1., 0.
    n = 0
    for c in (.05, .2, .5, .75, .9, .97):
        for d in np.linspace(c,1.,17):
            max_entropy = max(max_entropy,purity_trial(c,d))
        for _ in range(8):
            basis, _ = np.linalg.qr(rng.normal(size=(4,4)))
            x = basis[:,0]
            y = c*x+np.sqrt(1-c*c)*basis[:,1]
            phase_state = rng.normal(size=4)+1j*rng.normal(size=4)
            phase_state /= np.linalg.norm(phase_state)
            min_gap = min(min_gap, symmetric_test(x, y, phase_state))
            opt = (x+y)/np.linalg.norm(x+y)
            equality_err = max(equality_err, abs(symmetric_test(x,y,opt)))
            n += 1
    assert min_gap >= -1e-12 and equality_err < 1e-12
    return {"round":2690, "three_state_linear_entropy_trials":102,
            "example_c_half_d_three_quarters": round(purity_trial(.5,.75), 12),
            "largest_grid_linear_entropy":round(max_entropy,12),
            "symmetric_subspace_trials":n,
            "best_antisymmetric_preparation_max_error": round(equality_err,12),
            "minimum_gap_random_antisymmetric_preparations":round(min_gap,12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    result = run()
    if args.check:
        assert json.loads(path.read_bytes()) == result
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2690 independent PASS",hashlib.sha256(path.read_bytes()).hexdigest()[:12])
