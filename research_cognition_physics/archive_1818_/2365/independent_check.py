"""Four measured histories of the side port must represent a single effect."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def calculate():
    data = json.loads((HERE.parent / "2363" / "inputs.json").read_text(encoding="utf8"))
    old = data["cavity_2022"]
    eta = np.array(old["basis_efficiency"])
    p = eta.mean()
    f = old["success_process_fidelity"]
    phases = np.array([1, 1j, -1, -1j])
    amps = np.sqrt(eta)
    upper = amps.sum() ** 2
    side = abs(amps @ phases) ** 2
    t = (upper - 16 * p * f) / (upper - side)
    env = np.stack([np.full(4, np.sqrt(1 - t)), np.sqrt(t) * phases], axis=0)
    gram = env.conj().T @ env
    np.testing.assert_allclose(np.linalg.norm(env * amps, axis=0)**2, eta)
    np.testing.assert_allclose(np.linalg.norm((env * amps).sum(axis=1))**2 / (16*p), f)
    states = np.stack([np.outer(v, v.conj()) for v in env.T])
    np.testing.assert_allclose(states[0] + states[2], states[1] + states[3], atol=1e-14)

    hot = np.array([.6, .4, .6, .4])
    radius = np.sqrt(np.outer(hot, hot)) + np.sqrt(np.outer(1-hot, 1-hot))
    margins = [radius[i,j] - abs(gram[i,j]) for i in range(4) for j in range(i)]
    assert min(margins) > 0
    raw = np.vstack((eta * hot, eta * (1-hot)))
    capacities = np.sqrt(raw).sum(axis=1)**2 / 16
    assert capacities.sum() > p*f
    residual = hot[0] + hot[2] - hot[1] - hot[3]
    # A scalar half-effect reaches the minimum common l-infinity modification.
    np.testing.assert_allclose(np.max(np.abs(hot-.5)), abs(residual)/4)
    # The same heat probabilities can be realized with a different success Choi matrix.
    correct_fraction = p*f / capacities.sum()
    # A cyclic permutation sends every computational input to an orthogonal wrong row.
    U = np.diag(old["ideal_phases"])
    P = np.roll(np.eye(4), 1, axis=0)
    ks = []
    for row in raw:
        K = U @ np.diag(np.sqrt(row))
        pair = [np.sqrt(correct_fraction)*K, np.sqrt(1-correct_fraction)*P @ K]
        np.testing.assert_allclose(sum(k.conj().T @ k for k in pair), np.diag(row))
        ks += pair
    np.testing.assert_allclose(sum(abs(np.trace(U.conj().T @ k))**2 for k in ks)/(16*p), f)
    rd = lambda x: round(float(x), 10)
    return {"reference_efficiency":rd(p), "reference_process_fidelity":rd(f),
            "second_environment_population":rd(t), "requested_hot_fractions":hot.tolist(),
            "smallest_two_input_overlap_slack":rd(min(margins)),
            "summed_heat_capacity":rd(capacities.sum()), "ideal_projection_required":rd(p*f),
            "four_input_discrepancy":rd(residual), "minimum_uniform_rate_change":rd(abs(residual)/4),
            "alternative_correct_fraction":rd(correct_fraction)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = HERE / "independent_results.json"
    raw = (json.dumps(calculate(), indent=2, allow_nan=False)+"\n").encode()
    if args.check:
        if raw != out.read_bytes():
            raise SystemExit("2365 independent result mismatch")
    else:
        with out.open("xb") as f:
            f.write(raw)
    print("2365 independent", hashlib.sha256(raw).hexdigest()[:12])
