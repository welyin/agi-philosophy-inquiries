"""Two-stop calorimetry and the time-label degeneracy of terminal momentum."""
import argparse
from fractions import Fraction as F
import json
from pathlib import Path

import numpy as np

from check import directions


def calculate():
    n, weights = directions()
    scalar_pair = np.outer(weights, weights) * 0.75 * (1 + (n @ n.T)**2)
    projection = n @ np.array([0.13, -0.52, 0.87])
    # Three distinguishable slots. Test a momentum readout with a common
    # phase and a second readout that resolves the first two slots in time.
    differences = []
    for times in ((1, 1, 1), (1, 1, 0)):
        a, b, c = [np.exp(3j*t*projection) for t in times]
        first_pair = (a @ scalar_pair @ b) * (weights @ c)
        last_pair = (weights @ a) * (b @ scalar_pair @ c)
        differences.append(abs(first_pair-last_pair))
    assert differences[0] < 1e-14 and differences[1] > 0.01
    retain = (F(1,4), F(3,4))
    norm = sum(s*s for s in retain)/2
    cases = {}
    for name, w in (("scalar", F(1,10)), ("aligned", F(1,25))):
        z, weight = np.polynomial.legendre.leggauss(9)
        density = (1 + 5*float(w)*(3*z*z-1)/2)/2
        moment = sum(np.sum(weight*density*(float(s)*z)**2) for s in retain)/2
        assert abs((3*moment/float(norm)-1)/2 - float(w)) < 1e-12
        cases[name] = {"normalized_heat_second_moment": str(norm*(1+2*w)/3), "recovered_W": str(w)}
    return {"round": 2354, "independent_stopping": cases, "mean_squared_retention": str(norm),
            "paired_vs_permuted_directional_characteristic_difference": [round(float(x), 9) for x in differences],
            "one_half_of_emissions_fully_stopped_hidden_W_difference": str(F(1,2)*F(1,10))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    dest = Path(__file__).with_name("transfer_results.json")
    raw = (json.dumps(calculate(), indent=2) + "\n").encode()
    if args.check:
        if dest.read_bytes() != raw:
            raise SystemExit("transfer mismatch")
    else:
        with dest.open("xb") as file:
            file.write(raw)
    print("2354 heat and labelled impulses verified")
