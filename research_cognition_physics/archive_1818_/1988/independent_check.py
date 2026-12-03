"""Compare process fidelity with the entanglement of one fixed product input."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def fixed_input_bound(process_fidelity):
    return max(0.0, 4 * math.sqrt(process_fidelity) - 3) ** 2


def calculate():
    # Wan et al., Supplementary Table S2, second experimental dataset.
    ml = 0.851
    linear = 0.866
    lower = 0.845
    root2 = math.sqrt(2)
    # |+0> is mapped by the ideal CNOT to Phi+. Z on its first input
    # instead yields Phi-. The two-state loss channel extends to all inputs.
    probe = np.array([1., 0., 1., 0.]) / root2
    orthogonal = np.array([1., 0., -1., 0.]) / root2
    cnot = np.eye(4)[[0, 1, 3, 2]]
    r = 1 / root2
    proj = np.outer(probe, probe)
    keep = cnot @ (np.eye(4) - (1 - r) * proj)
    lose = cnot @ (math.sqrt(1 - r*r) * np.outer(orthogonal, probe))
    np.testing.assert_allclose(keep.T @ keep + lose.T @ lose, np.eye(4), atol=1e-14)
    channel_output = keep @ proj @ keep.T + lose @ proj @ lose.T
    np.testing.assert_allclose(channel_output, np.diag([.5, 0, 0, .5]), atol=1e-14)
    f_counter = sum(abs(np.trace(cnot.T @ k)) ** 2 for k in (keep, lose)) / 16
    threshold = ((3 + r) / 4) ** 2
    assert abs(f_counter - threshold) < 1e-14

    # Choi across Alice's (output,input) and Bob's (output,input).
    choi = cnot.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4) / 2
    schmidt = np.linalg.svd(choi, compute_uv=False)
    np.testing.assert_allclose(schmidt, [1/root2, 1/root2, 0, 0], atol=1e-14)
    partial_transpose = np.outer(choi.ravel(), choi.ravel()).reshape(4,4,4,4)
    partial_transpose = partial_transpose.transpose(0,3,2,1).reshape(16,16)
    np.testing.assert_allclose(max(abs(np.linalg.eigvalsh(partial_transpose))), 0.5)
    numbers = {
        "fixed_input_fidelity_lower_at_reported_95pct_lower": fixed_input_bound(lower),
        "fixed_input_fidelity_lower_at_ML": fixed_input_bound(ml),
        "fixed_input_fidelity_lower_at_linear_estimate": fixed_input_bound(linear),
        "highest_process_fidelity_with_separable_example_on_fixed_input": threshold,
        "resource_negativity_lower_if_only_LOCC_across_cut": lower - 0.5,
        "resource_logneg_lower_if_only_LOCC_across_cut": math.log2(2 * lower),
    }
    return {key: round(float(value), 10) for key, value in numbers.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = (json.dumps(calculate(), indent=2) + "\n").encode("utf-8")
    file = HERE / "independent_results.json"
    if args.check:
        if file.read_bytes() != output:
            raise ValueError("process and fixed-input comparison changed")
    else:
        file.write_bytes(output)
    print("1988 independent", hashlib.sha256(output).hexdigest()[:12])
