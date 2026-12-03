"""Finite mediator exchange, without direct outgoing-group couplings."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def round_result(x):
    return float(f"{x:.9g}") if abs(x) > 2e-23 else 0.


def inputs_and_reads():
    triple = []
    for w in range(4):
        v = np.array([sum(b) == w for b in itertools.product(range(2), repeat=3)], float)
        triple.append(v / np.linalg.norm(v))
    d = sum((-1)**k * np.kron(triple[k], triple[3-k]) for k in range(4)) / 2
    doublet = np.eye(8) - sum(np.outer(v, v) for v in triple)
    s = np.array([0., 1., -1., 0.]) / np.sqrt(2.)
    initial = np.kron(d, s)
    sector = np.array([i for i in range(256) if i.bit_count() == 4])
    def restrict(m):
        return m[np.ix_(sector, sector)]
    bus0 = restrict(np.kron(np.eye(64), np.outer(s, s)))
    success = restrict(np.kron(np.kron(doublet, doublet), np.outer(s, s)))
    eye = np.eye(256)
    couplings = []
    for r in range(6):
        swap = eye.reshape((2,)*8 + (256,)).swapaxes(r, 6).reshape(256, 256)
        couplings.append(restrict(swap / 2 - eye / 4))
    return initial[sector], bus0, success, couplings


def temporal_integral(t, gap):
    if gap == 0:
        return t*t / 2
    return t / (1j * gap) - np.expm1(-1j * gap * t) / gap**2


def report():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    state, bus0, success, bonds = inputs_and_reads()
    gap = cfg["gap"]
    out = {}
    for name, groups in cfg["examples"].items():
        a, b = map(np.array, groups)
        h0 = gap * (np.eye(len(state)) - bus0)
        interaction = sum(x * m for x, m in zip(np.r_[a,b], bonds))
        norms = np.sum((a-a.mean())**2) * np.sum((b-b.mean())**2)
        coefficient = np.vdot(success @ (interaction @ interaction @ state),
                               success @ (interaction @ interaction @ state)).real / 20
        assert np.isclose(coefficient, norms / 160)
        assert np.linalg.norm(success @ interaction @ state) < 1e-12
        energies, basis = np.linalg.eigh(h0+interaction)
        half_width = (abs(gap) + sum(abs(x) for x in np.r_[a,b])) / 2
        tests = []
        for t in cfg["times"]:
            psi = basis @ (np.exp(-1j*t*energies) * (basis.T @ state))
            p = np.linalg.norm(success @ psi)**2 / 5
            lower = max(0., np.sqrt(coefficient) * t**2 - (half_width*t)**3 / (6*np.sqrt(5)))**2
            assert p >= lower - 1e-16
            if norms == 0:
                assert p < 2e-25
            tests.append({"time": t, "yield": round_result(p), "rigorous_lower": round_result(lower),
                          "triplet_probability_after_color_pass":
                              round_result(np.linalg.norm(psi - bus0 @ psi)**2)})
        out[name] = {"coefficient": round_result(coefficient), "finite_runs": tests}
        if name != "varied":
            continue
        t = cfg["scale_test"]["time"]
        born = norms * abs(temporal_integral(t, gap))**2 / 40
        scaled = []
        for eps in cfg["scale_test"]["strengths"]:
            energies, basis = np.linalg.eigh(h0 + eps * interaction)
            psi = basis @ (np.exp(-1j*t*energies) * (basis.T @ state))
            scaled.append(round_result(np.linalg.norm(success @ psi)**2 / (5*eps**4)))
        out[name]["fixed_dwell_weak_contact_limit"] = round_result(born)
        out[name]["scaled_yields"] = scaled
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(report(), indent=2) + "\n").encode()
    target = HERE / "results.json"
    if parser.parse_args().check:
        assert target.read_bytes() == data
        print("2537 main", hashlib.sha256(data).hexdigest()[:12])
    else:
        target.write_bytes(data)
