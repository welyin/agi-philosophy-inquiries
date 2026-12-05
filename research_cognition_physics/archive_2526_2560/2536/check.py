"""Predict the heat-resolved six-packet yield using a four-packet calibration."""
import argparse
import hashlib
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def reference_four():
    singlet = np.array([0., 1., -1., 0.]).reshape(2, 2) / np.sqrt(2.)
    return np.einsum("ac,bd->abcd", singlet, singlet).ravel()


def reference_six():
    states = []
    for number in range(4):
        state = np.array([sum(word) == number for word in itertools.product(range(2), repeat=3)],
                         dtype=float)
        states.append(state / np.linalg.norm(state))
    initial = sum((-1)**k * np.kron(states[k], states[3-k]) for k in range(4)) / 2
    doublet = np.eye(8) - sum(np.outer(s, s) for s in states)
    return initial, np.kron(doublet, doublet)


def pair_sectors(ket, sites):
    dims = (2,) * (ket.size.bit_length() - 1)
    exchanged = ket.reshape(dims).swapaxes(*sites).ravel()
    return (ket + exchanged) / 2, (ket - exchanged) / 2


def compare(amplitudes):
    # Each pair labels one unobserved ancillary output (including a purification).
    # Its two complex entries are the triplet and singlet amplitudes.
    four = reference_four()
    six, collect = reference_six()
    a4, b4 = pair_sectors(four, (0, 1))
    a6, b6 = pair_sectors(six, (0, 3))
    m, k, yield_six = 0., 0., 0.
    for triplet, singlet in amplitudes:
        out = triplet * a4 + singlet * b4
        m += np.vdot(out, out).real
        k += abs(np.vdot(four, out))**2
        received = collect @ (triplet * a6 + singlet * b6)
        yield_six += np.vdot(received, received).real / 5
    expectation = 32/135 * (m-k)
    assert abs(expectation - yield_six) < 5e-14
    return {"four_heat": m, "four_heat_and_both_return": k, "six_heat_and_split": yield_six}


def numbers(obj):
    return {key: (float(f"{v:.10g}") if abs(v) > 1.e-18 else 0.) for key, v in obj.items()}


def report():
    cfg = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    rails = [cfg[name] for name in cfg["rail_order"]]
    priors = []
    for word in cfg["targets"]:
        prior = Fraction(1)
        for row, level in zip(rails, word):
            assert sum(row) == cfg["population"]
            prior *= Fraction(row[int(level)], sum(row))
        priors.append(prior)
    start, final = map(float, priors)
    dark = 1 - start - final
    rows = []
    for plus, minus in cfg["pulse_angles"]:
        jump = -1j * np.sin([plus, minus])
        stay = np.cos([plus, minus])
        hist = {"+1": compare([np.sqrt(start) * jump]),
                "-1": compare([np.sqrt(final) * jump]),
                "0": compare([np.sqrt(dark) * np.ones(2),
                              np.sqrt(start) * stay, np.sqrt(final) * stay])}
        assert abs(sum(r["four_heat"] for r in hist.values()) - 1) < 1.e-13
        rows.append({t: numbers(values) for t, values in hist.items()})
    # Nonparallel output records in the same heat bin; marginal probabilities
    # alone miss their overlap.
    partially_distinguishable = compare([(0.5, 0.25j), (0.2j, 0.6)])
    return {"stock_priors": [str(p) for p in priors], "heat_runs": rows,
            "unresolved_environment": numbers(partially_distinguishable)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = (json.dumps(report(), indent=2) + "\n").encode()
    target = HERE / "results.json"
    if parser.parse_args().check:
        assert target.read_bytes() == data
        print("2536 main", hashlib.sha256(data).hexdigest()[:12])
    else:
        target.write_bytes(data)
