"""Sequential area and outgoing-energy readers of the original complete terminal."""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "1823" / "independent_check.py"
OUT = HERE / "independent_results.json"
Q, C, D = F(2, 7), F(3, 5), F(2, 5)


def probabilities(previous, incoming):
    if previous == 0:
        return (0, 1) if incoming else (1, 0)
    return (0, 1) if incoming else (D, C)


def physical_history_check():
    previous = runpy.run_path(str(PREVIOUS))
    original = runpy.run_path(str(previous["LEGACY"]))
    _, w, rotations, _ = original["carrier"]()
    nflags = len(rotations)
    assert nflags == 720
    operators = {}
    for incoming in (0, 1):
        kraus = previous["contact_kraus"](w, rotations, incoming)
        for outgoing in (0, 1):
            i = (2*incoming + outgoing) * nflags
            operators[incoming, outgoing] = previous["superoperator"](kraus[i:i+nflags])
    bell = np.zeros(14)
    bell[[0, 3]] = 1/math.sqrt(2)
    layer = [(0, F(1), np.outer(bell, bell))]
    events = nonzero = 0
    for _ in range(4):
        next_layer = []
        for previous_sector, prior, joint in layer:
            for incoming in (0, 1):
                for outgoing in (0, 1):
                    after = previous["apply"](operators[incoming, outgoing], joint)
                    for sector in (0, 1):
                        branch = after.copy()
                        excluded = slice(0, 4) if sector else slice(4, 14)
                        branch[excluded, :] = 0
                        branch[:, excluded] = 0
                        events += 1
                        weight = prior * probabilities(previous_sector, incoming)[sector]
                        if incoming - outgoing != sector - previous_sector:
                            weight = F()
                        reference = np.trace(branch.reshape(7, 2, 7, 2), axis1=0, axis2=2)
                        np.testing.assert_allclose(reference, float(weight)*np.eye(2)/2,
                                                   rtol=0, atol=3e-12)
                        if weight:
                            nonzero += 1
                            next_layer.append((sector, weight, branch))
                        else:
                            np.testing.assert_allclose(branch, 0, rtol=0, atol=3e-12)
        layer = next_layer
    return {"steps": 4, "original_flag_dimension": nflags,
            "tested_conditional_terminal_blocks": events, "nonzero_blocks": nonzero}


def posterior_and_inverse(k):
    words = list(product(range(2), repeat=k))
    transition = np.zeros((len(words), len(words)))
    guess_probability = F()
    expected_readers = F()
    ambiguity_distribution = {}
    for zi, z in enumerate(words):
        visits = sum(x*y for x, y in zip((0,)+z, z))
        total, best, count = F(), F(), 0
        for ri, r in enumerate(words):
            likelihood = math.prod(probabilities(prev, bit)[nxt]
                                   for prev, bit, nxt in zip((0,)+z, r, z))
            transition[zi, ri] = float(likelihood)
            if not likelihood:
                continue
            count += 1
            unconditioned = likelihood * Q**sum(r) * (1-Q)**(k-sum(r))
            total += unconditioned
            best = max(best, unconditioned)
            for prev, nxt, bit in zip((0,)+z, z, r):
                out = bit - nxt + prev
                recovered = out if prev == nxt == 1 else int(nxt == 1)
                assert out in (0, 1) and recovered == bit
        assert count == 2**visits and best == total * F(3, 5)**visits
        ambiguity_distribution[visits] = ambiguity_distribution.get(visits, F()) + total
        expected_readers += visits * total
        guess_probability += best
    assert sum(ambiguity_distribution.values()) == 1
    predicted = F(5,14)*(k-F(7,4)*(1-F(3,7)**k))
    assert expected_readers == predicted
    # Independent inverse on all 2^k outcome frequencies, including the
    # norm restricted to differences between normalized probability laws.
    inverse = np.linalg.inv(transition)
    norm = max(float(np.sum(np.abs(c-e)))/2 for c in inverse.T for e in inverse.T)
    m = k//2
    sharp = F(4**m) if k%2 else F(4**m+4**(m-1), 2)
    np.testing.assert_allclose(norm, float(sharp), atol=1e-10, rtol=0)
    return {"area_only_one_run_MAP": str(guess_probability),
            "correcting_outgoing_reads_mean": str(expected_readers),
            "distribution_inverse_sharp_TV": str(sharp)}


def calculate():
    # Weighted transfer matrix for guessing the whole initial thermal stream.
    v0, v1 = F(1), F(0)
    curves = {}
    for k in range(1, 41):
        v0, v1 = (5*v0 + 2*v1)/7, (2*v0 + 3*v1)/7
        if k <= 6:
            curves[str(k)] = posterior_and_inverse(k)
            assert F(curves[str(k)]["area_only_one_run_MAP"]) == v0+v1
        elif k in (10, 20, 40):
            curves[str(k)] = {"area_only_one_run_MAP": str(v0+v1),
                              "decimal": round(float(v0+v1), 10)}
    entropy = -sum(float(t)*math.log2(float(t)) for t in (D,C))
    return {"schema": 1, "inlet_population": str(Q), "physical": physical_history_check(),
            "four_leg_initial_curves": curves,
            "stationary_reads_per_contact": "5/14",
            "stationary_hidden_bits_per_contact": round(float(F(5,14))*entropy, 10),
            "area_only_MAP_exponential_rate": round((4+math.sqrt(5))/7, 10)}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        if json.loads(OUT.read_bytes()) != result:
            raise SystemExit("Stored independent results differ.")
    else:
        OUT.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print("1826 independent PASS", sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12])
