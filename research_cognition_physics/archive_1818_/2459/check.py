"""Bound the error in a mean beam area and test lower-order timing ambiguities."""
import argparse
from fractions import Fraction as F
import hashlib
from itertools import combinations, product
import json
from math import factorial, prod
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def absolute_tail(b, p, limit):
    coefficients = [b**j / (factorial(j) * (j+1)**(j+1)) for j in range(limit+1)]
    area_terms = [sum(coefficients[i]*coefficients[r-i] for i in range(r+1))
                  for r in range(limit+1)]
    ratio = 2*b/(limit+2)
    assert ratio < 1
    rest = (2*b)**(limit+1)/factorial(limit+1)/(1-ratio)
    return sum(area_terms[p+1:]) + rest


def scalar_area(bits, budget):
    size = len(bits)
    step = F(1, size+1)
    position, slope = F(0), F(1)
    for active in bits:
        position += step*slope
        slope -= active*budget/size*position
    return (position + step*slope)**2


def parity_means(size, b):
    laws = [[bits for bits in product((0,1),repeat=size) if sum(bits)%2==parity]
            for parity in (0,1)]
    for degree in range(size):
        for indices in combinations(range(size),degree):
            assert sum(prod(bits[i] for i in indices) for bits in laws[0]) == sum(
                prod(bits[i] for i in indices) for bits in laws[1])
    return [sum(scalar_area(bits,b) for bits in pool)/len(pool) for pool in laws]


def matrix_test(rng, budget):
    sites = np.sort(rng.uniform(.02, .98, size=6))
    raw = rng.normal(size=(len(sites),2,2))
    raw += raw.transpose(0,2,1).copy()
    kicks = raw * (float(budget) / sum(np.linalg.norm(a,2) for a in raw))
    # Direct transport at full strength and polynomial transport by degree.
    pos, slope = np.zeros((2,2)), np.eye(2)
    coeff_pos = np.zeros((len(sites)+1,2,2))
    coeff_slope = np.zeros_like(coeff_pos)
    coeff_slope[0] = np.eye(2)
    last = 0.
    for time, kick in zip(sites,kicks):
        pos = pos + (time-last)*slope
        slope = slope - kick @ pos
        coeff_pos += (time-last)*coeff_slope
        coeff_slope[1:] -= kick @ coeff_pos[:-1]
        last = time
    end = pos+(1-last)*slope
    coeff_pos += (1-last)*coeff_slope
    terms = np.zeros(2*len(sites)+1)
    for i, left in enumerate(coeff_pos):
        for j, right in enumerate(coeff_pos):
            terms[i+j] += left[0,0]*right[1,1] - left[1,0]*right[0,1]
    exact = np.linalg.det(end)
    assert exact > 0 and abs(sum(terms)-exact) < 1e-12
    for p in range(6):
        assert abs(sum(terms[:p+1])-exact) <= float(absolute_tail(budget,p,16)) + 5e-14


def compute(cfg):
    b, tolerance = F(cfg["budget"]), F(cfg["target_error"])
    limit = cfg["remainder_order"]
    tails = [absolute_tail(b,p,limit) for p in range(6)]
    rows = []
    for degree in cfg["parity_degrees"]:
        even, odd = parity_means(degree,b)
        assert even != odd
        rows.append({"packets":degree,"even_area":round(float(even),12),
                     "odd_area":round(float(odd),12), "exact_difference":str(even-odd)})
    rng = np.random.default_rng(cfg["seed"])
    for _ in range(32):
        matrix_test(rng,b)
    return {"round":2459,"uniform_error_upper_by_order":[float(x) for x in tails],
            "first_sufficient_order_in_this_bound":next(i for i,t in enumerate(tails) if t<tolerance),
            "parity_examples":rows,"noncommuting_matrix_checks":32}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    replay = parser.parse_args().check
    result = compute(json.loads((HERE/"inputs.json").read_bytes()))
    path = HERE/"results.json"
    if path.exists() or replay:
        assert result == json.loads(path.read_bytes())
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("2459 primary",hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
