"""Two measured calibration preparations predict a held-out terminal instrument."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
EYE = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
SINGLET = np.array([0, 1, -1, 0]) / np.sqrt(2)
BELL_PARTNER = np.array([1, 0, 0, 1]) / np.sqrt(2)


def density(vector):
    return np.outer(vector, vector.conj())


def rotations():
    # Distinct physical rotations identified by their action on address tests.
    generators = [(X + Z) / np.sqrt(2), np.diag([1, 1j])]
    queue = [EYE]
    group = {}
    while queue:
        unit = queue.pop()
        key = tuple(round((np.trace(p @ unit @ q @ unit.conj().T).real / 2))
                    for q in [X, Y, Z] for p in [X, Y, Z])
        if key in group:
            continue
        group[key] = np.kron(unit, unit)
        queue.extend(g @ unit for g in generators)
    assert len(group) == CFG["joint_address_rotations"]
    return list(group.values())


def twirl(state, group):
    return sum(g @ state @ g.conj().T for g in group) / len(group)


def late_instrument(addr, terminal, hits):
    # A general known example lets the old cargo interact with the address.
    # A Bell partner left outside measures its action as a full Choi experiment.
    initial = np.kron(addr, density(BELL_PARTNER))
    evolved = terminal @ initial @ terminal.conj().T
    blocks = evolved.reshape(4, 4, 4, 4)
    return np.stack([sum(weights[a] * blocks[a, :, a, :] for a in range(4)) / 16
                     for weights in (hits, 1-hits)])


def verify():
    group = rotations()
    rng = np.random.default_rng(CFG["seed"])
    rand = rng.normal(size=(8, 8)) + 1j*rng.normal(size=(8, 8))
    terminal = np.kron(np.linalg.qr(rand)[0], EYE)
    hits = np.array(CFG["detector_hit_given_address"])
    singlet = density(SINGLET)
    triplet_source = density(np.kron(EYE, Z) @ SINGLET)
    singlet_cal = twirl(singlet, group)
    triplet_cal = twirl(triplet_source, group)
    residuals = [np.linalg.norm(singlet_cal - singlet),
                 np.linalg.norm(triplet_cal - (np.eye(4)-singlet)/3)]
    cm = late_instrument(singlet_cal, terminal, hits)
    ct = late_instrument(triplet_cal, terminal, hits)
    # The readout below uses a separate, cargo-preserving dock with unequal errors.
    def click(addr):
        return np.trace(addr @ np.diag(hits)).real / 16

    a, b = click(singlet_cal), click(triplet_cal)
    rows = []
    for theta in CFG["angles"]:
        left = (EYE + 1j*X) / np.sqrt(2)
        axis = (X + Y - Z) / np.sqrt(3)
        right = left @ (np.cos(theta)*EYE + 1j*np.sin(theta)*axis)
        addr = twirl(density(np.kron(left, right) @ SINGLET), group)
        w = abs(np.trace(left.conj().T @ right)/2)**2
        result = late_instrument(addr, terminal, hits)
        residuals += [np.linalg.norm(result - (w*cm+(1-w)*ct))]
        f = click(addr)
        estimate = (f-b) / (a-b)
        residuals.append(abs(estimate - w))
        rows.append({"theta": round(theta, 7), "raw_click_per_dispatch": round(f, 9),
                     "single_cargo_distance_squared_from_encounters": round((1-estimate)/16, 9)})
    # All outcomes retain the full neutral-pair mass.
    residuals.append(abs(np.trace(cm.sum(axis=0)).real - 1/16))
    assert max(residuals) < 1e-12
    return {"round": 2699, "rotations": len(group), "choi_outcomes": 2,
            "neutral_pair_mass": 1/16, "singlet_baseline": round(a, 9),
            "triplet_baseline": round(b, 9), "held_out": rows,
            "largest_discrepancy_12dp": round(max(residuals), 12)}


if __name__ == "__main__":
    data = (json.dumps(verify(), indent=2) + "\n").encode()
    path = HERE / "results.json"
    if "--check" in sys.argv or path.exists():
        assert path.read_bytes() == data
    else:
        with path.open("xb") as stream:
            stream.write(data)
    print("2699 verified", hashlib.sha256(data).hexdigest()[:12])
