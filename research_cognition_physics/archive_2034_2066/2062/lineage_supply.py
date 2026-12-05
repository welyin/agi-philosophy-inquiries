"""Certify product pair production at arbitrarily correlated descendants of one O."""
import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import json
from math import comb
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def supply(number, children):
    ready, parked, births = [""], [], 0
    while len(ready) < number:
        parent = ready.pop(0)
        level = [(parent, 0)]
        for active_role in [0, 1, 3]:
            next_level = []
            for address, role in level:
                if role != active_role:
                    parked.append((address, role))
                    continue
                births += 1
                left, right = children(role, 0)
                next_level.extend([(address + "L", left), (address + "R", right)])
            level = next_level
        ready.extend(address for address, role in level if role == 0)
        parked.extend((address, role) for address, role in level if role != 0)
    assert len(parked) == 4*(number-1) and births == 5*(number-1)
    return births, Counter(role for _, role in parked)


def calculate():
    old = runpy.run_path(str(HERE.parent / "../archive_2001_2033/2009/independent_check.py"))
    children = runpy.run_path(str(HERE.parent / "../archive_2001_2033/2004/check.py"))["children"]
    plus, minus = [old["prepared_leaf_pairs"](s)[0] for s in [1, 0]]
    probabilities = []
    for weight in range(4):
        dimension = comb(3, weight)
        template = np.eye(dimension) / np.sqrt(dimension)
        probability = F(dimension, 8)
        for material in (plus, minus):
            packet = old["block"](material, weight)
            amplitude = np.vdot(template, packet)
            assert np.allclose(amplitude * template, packet)
            assert np.isclose(abs(amplitude)**2, float(probability))
        probabilities.append(probability)
    # Scalar branch effects tensor exactly, including on entangled O ports.
    assert sum(p*q for p in probabilities for q in probabilities) == 1
    n = 12
    births, parked = supply(n, children)
    accepted = probabilities[1]
    enough = sum(comb(n, j) * accepted**j * (1-accepted)**(n-j) for j in range(2, n+1))
    return {"trial_branches": n, "trunk_births": births,
            "parked_C_and_B": [parked[3], parked[2]], "module_births": 15*n,
            "total_prepared_blanks_for_trunk_and_modules": births+15*n,
            "registered_one_orientation": str(accepted),
            "probability_at_least_two_good_pairs": str(enough),
            "probability_at_least_two_good_pairs_decimal": round(float(enough), 12),
            "chance_each_colour_packet_passes_and_both_heat_bits_excited_for_two_fixed_attempts":
                str((accepted * F(2, 7))**2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2) + "\n").encode()
    result = HERE / "lineage_supply_results.json"
    if args.check:
        assert json.loads(result.read_bytes()) == json.loads(data)
    else:
        result.write_bytes(data)
    print(hashlib.sha256(data).hexdigest()[:12])
