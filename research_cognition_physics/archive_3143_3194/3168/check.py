"""Follow all fermionic signs and link charges, then reconstruct unresolved flux weights."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def hop(bits, source, dest):
    assert bits >> source & 1 and not bits >> dest & 1
    middle = ((1 << max(source, dest)) - 1) ^ ((1 << (min(source, dest)+1))-1)
    parity = (bits & middle).bit_count() % 2
    return bits ^ (1 << source) ^ (1 << dest), (-1)**parity


def densities(bits, charges, flavor, length):
    total = np.zeros(length, dtype=int)
    for j in range(length):
        for index, q in enumerate(charges):
            total[j] += q*((bits >> (index*length+j)) & 1)
        total[j] += charges[flavor]*((bits >> (len(charges)*length+j)) & 1)
    return total


def execute(inp):
    length = inp["ring_size"]
    charges = inp["charge_flavors"]
    count = inp["occupation_per_flavor"]
    order = inp["link_order"]
    fills = list(itertools.combinations(range(length), count))
    rng = np.random.default_rng(3168)
    tests = 0
    for flavor in (0, 4):
        for tag in fills:
            for electric_zero in range(order):
                occupied = [fills[rng.integers(len(fills))] for _ in charges]
                occupied[flavor] = tag
                bits = sum(1 << (s*length+j) for s, sites in enumerate(occupied) for j in sites)
                original = bits
                rho = densities(bits, charges, flavor, length)
                assert sum(rho) == 0
                old_links = (electric_zero + np.cumsum(rho)) % order
                links = old_links.copy()
                first = next(j for j in range(length) if bits >> (flavor*length+j) & 1)
                guide = len(charges)*length
                bits, sign = hop(bits, flavor*length+first, guide+first)
                for step in range(length):
                    j = (first+step) % length
                    bits, factor = hop(bits, guide+j, guide+(j+1)%length)
                    sign *= factor
                    links[j] = (links[j]-charges[flavor]) % order
                    assert np.all((links-np.roll(links, 1)-densities(bits, charges, flavor, length)) % order == 0)
                bits, factor = hop(bits, guide+first, flavor*length+first)
                assert bits == original and sign*factor == 1
                assert np.all((links-old_links+charges[flavor]) % order == 0)
                tests += 1
    labels = inp["candidate_flux_indices"]
    def contrast(q, k):
        return float(np.cos(2*np.pi*q*k/order))
    probabilities = {str(k): [round((1+contrast(q,k))/2,8) for q in (-2,3)] for k in labels}
    selected = (0,2,4,6)
    matrix = np.array([[1, contrast(-2,k), contrast(3,k),
                        contrast(-2,k)*contrast(3,k)] for k in selected]).T
    weights = np.array([.12,.41,.18,.29])
    moments = matrix @ weights
    assert np.allclose(np.linalg.solve(matrix,moments), weights)
    odd_demo = np.array([2,5,6,9])
    mixture = np.array([.4,.2,.25,.15])
    weak = np.array([contrast(3,k) for k in odd_demo])
    discordance = mixture @ ((1-weak**2)/2)
    assert abs(2*discordance - mixture[odd_demo%2==1].sum()) < 1e-12
    return {"local_gauss_histories_tested": tests, "readout_order":["color_q-2","weak_q3"],
            "bright_probabilities": probabilities, "even_classes_k":list(selected),
            "even_moment_matrix":np.round(matrix,8).tolist(),
            "invertible_determinant":round(float(np.linalg.det(matrix)),8),
            "demonstration_moments":np.round(moments,8).tolist(),
            "even_class_weights_recovered":weights.tolist(),
            "weak_disagreement_probability_in_second_demo":round(discordance,8),
            "inferred_odd_flux_fraction":round(2*discordance,8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = execute(json.loads((HERE/"inputs.json").read_bytes()))
    if args.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("3168 Gauss constraints, return signs and charge-resolved records OK")
    else:
        print(json.dumps(result, indent=2))
