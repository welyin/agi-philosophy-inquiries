"""Choi endpoint purity obstruction on the actual two-qubit signal registers."""
import argparse
import json
from math import cos, sin
from pathlib import Path

import numpy as np


I = np.eye(2, dtype=complex)
X = I[::-1]
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1., -1.])
BELL = np.eye(2).reshape(-1) / np.sqrt(2)
FRAME = np.column_stack([np.kron(I, u) @ BELL for u in (I, 1j * X, 1j * Y, 1j * Z)])
SWAP = np.eye(16).reshape(4, 4, 16).transpose(1, 0, 2).reshape(16, 16)
SYM = (np.eye(16) + SWAP) / 2


def close(actual, expected):
    return np.allclose(actual, expected, rtol=0.0, atol=1e-12)


def outer(v):
    return np.outer(v, v.conj())


def endpoint(t):
    return np.kron(I, cos(t) * I + 1j * sin(t) * Y) @ BELL


def compare_pair(theta, offset):
    x, y = endpoint(offset), endpoint(offset + theta)
    mid = endpoint(offset + theta / 2)
    v = np.kron(x, y)
    sym = SYM @ v
    anti = v - sym
    sym_out = (sym.reshape(4, 4)) @ (sym.reshape(4, 4)).conj().T
    p_anti = np.vdot(anti, anti).real
    tight = sym_out + p_anti * outer(mid)
    spectrum = np.linalg.eigvalsh(sym_out)[-2:]
    c = cos(theta)
    assert close(spectrum, [(1 - c)**2 / 4, (1 + c)**2 / 4])
    assert close(1 - np.vdot(mid, tight @ mid).real, (1 - c)**2 / 4)
    assert close(np.trace(tight), 1.0)
    # Discard a fair direction choice; the data remains mixed off the diagonal.
    mixed = (outer(x) + outer(y)) / 2
    assert close(1 - np.vdot(mid, mixed @ mid).real, (1 - c) / 2)
    fixed_plane = sym_out + p_anti * outer(BELL)
    return 1 - np.vdot(mid, fixed_plane @ mid).real


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    assert close(FRAME.conj().T @ FRAME, np.eye(4))
    pairs = []
    for interval in (0.15, 0.4, 0.8, 1.2):
        errors = [compare_pair(interval, j * np.pi / 32) for j in range(32)]
        c = cos(interval)
        assert close(np.mean(errors), (1 - c) / 2)
        pairs.append({"angular_interval": interval, "c": round(c, 10),
                      "any_pure_endpoint_lower": round((1 - c)**2 / 4, 10),
                      "circle_worst_midpoint_optimum": round((1 - c) / 2, 10)})
    keep = FRAME @ np.diag([1, 0.5, 0.5, 0.5]) @ FRAME.conj().T
    fail = FRAME @ np.diag([0, np.sqrt(.75), np.sqrt(.75), np.sqrt(.75)]) @ FRAME.conj().T
    assert close(keep.conj().T @ keep + fail.conj().T @ fail, np.eye(4))
    x = endpoint(0.4)
    ok = keep @ x
    mass = np.vdot(ok, ok).real
    assert close(ok / np.sqrt(mass), endpoint(np.arctan(0.5 * np.tan(0.4))))
    result = {"round": 2690, "real_choi_plane_poses_per_interval": 32, "pairs": pairs,
              "heralded_contraction": {"input_angle": 0.4, "slope_ratio": 0.5,
                                       "success_probability": round(float(mass), 10)},
              "tolerance": 1e-12}
    target = Path(__file__).with_name("results.json")
    if checking:
        assert json.loads(target.read_text(encoding="utf-8")) == result
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("2690 verified", len(pairs) * 32, "pairs", result["heralded_contraction"])


if __name__ == "__main__":
    main()
