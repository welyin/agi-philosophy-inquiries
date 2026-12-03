"""Use the actual first tick of the archived seed before the geometry transfer."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
SEED = HERE.parents[2] / "猜想/知行闭环的分化与物质生成猜想/闭环分化验证"
sys.path.insert(0, str(SEED))
import quantum_recursive_ports as original


def compute():
    actual, clock = original.tick(original.seed(0, 0), 0, 7)
    # Each active four-level cell has an explicitly ready two-level subspace.
    code = actual[1, 0, 0, :2, :2, 0, 0, :].reshape(4, 2)
    np.testing.assert_allclose(code.conj().T @ code, np.eye(2), atol=2e-14)
    y = np.array([[0, -1j], [1j, 0]])
    projectors = {s: (np.eye(2) + s * y) / 2 for s in (-1, 1)}
    model = json.loads((HERE / "results.json").read_bytes())["branches"]
    residuals = {r["delivered_charge_sign"]: r["receipts"]["charge_dependent_volume"]["residual_against_area"]
                 for r in model}
    weights = {}
    entanglement_fidelity = 0.0
    avg = signed = 0.0
    for s, first in projectors.items():
        selected = np.kron(first, np.eye(2)) @ code
        np.testing.assert_allclose(np.kron(first, projectors[-s]) @ code, selected, atol=2e-14)
        logical = code.conj().T @ selected
        np.testing.assert_allclose(code @ logical, selected, atol=2e-14)
        p = float(np.linalg.norm(selected[:, 0]) ** 2)
        weights[str(s)] = round(p, 12)
        avg += p * residuals[s]
        signed += p * s * residuals[s]
        entanglement_fidelity += abs(np.trace(logical)) ** 2 / 4
    np.testing.assert_allclose([sum(weights.values()), entanglement_fidelity], [1, 0.5], atol=2e-14)
    return {"first_tick_clock": clock, "preparation": "ready logical |0>, both spare cells blank",
            "joint_opposite_charge_probabilities": weights, "mean_residual": round(avg, 12),
            "signed_residual": round(signed, 12), "unused_public_tag_bell_return_fidelity": round(float(entanglement_fidelity), 12)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    result = compute()
    encoded = (json.dumps(result, indent=2) + "\n").encode()
    dest = HERE / "source_results.json"
    if check:
        if json.loads(dest.read_bytes()) != result:
            raise SystemExit("Source tag verification differs.")
    else:
        dest.write_bytes(encoded)
    print(hashlib.sha256(encoded).hexdigest()[:12])
