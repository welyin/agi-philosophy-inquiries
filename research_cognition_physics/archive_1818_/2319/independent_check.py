"""Neutral two-time exchange tests on four actual three-state daughters."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from math import sqrt
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE = HERE.parent


def cycle_type(p):
    visited = set()
    lengths = []
    for i in range(4):
        if i not in visited:
            j, n = i, 0
            while j not in visited:
                visited.add(j)
                j = p[j]
                n += 1
            lengths.append(n)
    return tuple(sorted(lengths))


def calculate():
    assert json.loads((STAGE/"2316/results.json").read_bytes())["traceless_lie_dimension"] == 8
    order = list(permutations(range(4)))
    ids = {p:i for i,p in enumerate(order)}
    adjacent = [(1,0,2,3), (0,2,1,3), (0,1,3,2)]
    maps = {p:np.eye(81).reshape((3,)*4+(81,)).transpose((*p,4)).reshape(81,81) for p in order}
    character = {(1,1,1,1):3, (1,1,2):-1, (2,2):-1, (1,3):0, (4,):1}
    code = sum(character[cycle_type(p)]*u for p,u in maps.items())/8
    np.testing.assert_allclose(code @ code, code, atol=1e-14)
    d = int(round(np.trace(code)))
    assert d == 9
    anti123 = sum((-1)**sum(p[i]>p[j] for i in range(4) for j in range(i+1,4))*maps[p]
                  for p in order if p[3]==3)/6
    np.testing.assert_allclose(anti123 @ code, anti123, atol=1e-14)
    fault = np.eye(81)-2*anti123
    faulty_flips, independent_flips = [], []
    for trans in adjacent:
        swap = maps[trans]
        comm = (swap @ fault - fault @ swap) @ code
        faulty_flips.append(float(np.linalg.norm(comm, "fro")**2/(4*d)))
        low_positive = (1+np.trace(swap @ code)/d)/2
        high_positive = (1+np.trace(swap)/81)/2
        independent_flips.append(low_positive*(1-high_positive)+(1-low_positive)*high_positive)
    np.testing.assert_allclose(faulty_flips, [0,0,16/27], atol=1e-13)
    np.testing.assert_allclose(independent_flips, [5/9]*3, atol=1e-13)
    ent_fidelity = abs(np.trace(fault @ code)/d)**2
    assert abs(ent_fidelity-1/9)<1e-13

    # Exact integer annihilator of the regular-representation Laplacian.
    eye = np.eye(24, dtype=np.int64)
    lap = 3*eye.copy()
    for p in order:
        for trans in adjacent:
            lap[ids[tuple(p[i] for i in trans)],ids[p]] -= 1
    np.testing.assert_array_equal(lap, lap.T)
    value = lap.copy()
    for root in (2,4,6):
        value = value @ (lap-root*eye)
    for center, radicand in ((2,2),(3,3),(4,2)):
        shift = lap-center*eye
        value = value @ (shift @ shift-radicand*eye)
    np.testing.assert_array_equal(value, np.zeros_like(value))
    gap = 2-sqrt(2)
    assert abs(np.linalg.eigvalsh(lap)[1]-gap)<1e-12
    return {"round":2319,"sector":"[211]", "full_four_slot_size":81, "sector_dimension":d,
            "conditional_schur_sector_probability_from_I81": "1/9",
            "local_antisymmetric_phase": {
                "link_flips_12_23_34":["0","0","16/27"],
                "logical_partner_return":"1/9"},
            "independent_fresh_edges": {
                "link_flips_12_23_34":["5/9"]*3,
                "output_sector_acceptance":"1/9",
                "logical_partner_return_and_sector_accept":"1/81"},
            "adjacent_swap_laplacian_gap": round(gap,10),
            "failure_upper_bound_for_three_flips_each_at_most_1e_minus_4": round(54e-4/gap,10),
            "hypothetical_calibrated_channels": True}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    data = (json.dumps(calculate(),indent=2,allow_nan=False)+"\n").encode()
    target = HERE/"independent_results.json"
    if cli.parse_args().check:
        if target.read_bytes()!=data:
            raise SystemExit("2319 independent result mismatch")
    else:
        with target.open("xb") as out:
            out.write(data)
    print("2319 independent", sha256(data).hexdigest()[:12])
