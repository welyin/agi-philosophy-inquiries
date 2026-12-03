"""Check reciprocity, all launched currents, and the retained spin partner."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
J = np.array([[0, 1], [-1, 0]])


def completion(a, b):
    # Leads are ordered (L, R, X), spin within each lead.
    s, c = np.sqrt(a), np.sqrt(1-a)
    cg = np.sqrt(b/a) if a else 1.
    sg = np.sqrt(1-cg**2)
    left = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    right = np.array([[1, 0, 0], [0, cg, -sg], [0, sg, cg]])
    spin_up = left @ right
    full = np.zeros((6, 6), complex)
    full[::2, ::2] = spin_up
    full[1::2, 1::2] = spin_up.T
    dual = np.kron(np.eye(3), J)
    assert np.allclose(full, dual @ full.T @ dual.conj().T)
    assert np.allclose(full.conj().T @ full, np.eye(6))
    return full


def flux(block):
    return np.linalg.norm(block, "fro")**2/2


def clean(a):
    return round(float(a), 10)


def report():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    cases = []
    for a, b in cfg["channel_cases"]:
        s = completion(a, b)
        t = s[2:4, :2]
        trans = flux(t)
        sigma = t @ t.conj().T / (2*trans)
        pol = np.ptp(np.linalg.eigvalsh(sigma))
        assert np.allclose(np.linalg.eigvalsh(t.conj().T@t), [b,a])
        left_loss, right_missing = flux(s[4:, :2]), flux(s[2:4, 4:])
        assert np.isclose(left_loss, trans*pol) and right_missing + 1e-14 >= trans*pol
        singular = np.linalg.svd(t, compute_uv=False)
        bell = sum(singular)**2 / (4*trans)
        assert np.isclose(bell, (1+np.sqrt(max(0, 1-pol*pol)))/2)
        cases.append({"T": clean(trans), "polarization": clean(pol),
                      "outside_R_after_L": clean(left_loss),
                      "into_R_from_extra_modes": clean(right_missing),
                      "L_reflection": clean(flux(s[:2,:2])),
                      "R_reflection": clean(flux(s[2:4,2:4])),
                      "best_unitary_Bell_given_collected": clean(bell),
                      "heralded_exact_spin_inverse_per_launch": clean(b)})
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(report(), indent=2) + "\n").encode()
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert path.read_bytes() == data
        print("2540 main", hashlib.sha256(data).hexdigest()[:12])
    else:
        path.write_bytes(data)
