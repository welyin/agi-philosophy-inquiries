"""Counterflow with fixed diagonal stress, fixed kinetic inventory and zero net angular momentum."""
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import numpy as np


def streams(beta, speed):
    # Length in inner half-side units. Both lanes at each site run at |speed|.
    radii = (1, 2)
    energies_per_length = (1 / speed, 1 / (4 * speed))
    rows = []
    for radius, density, sense in zip(radii, energies_per_length, (1, -1)):
        plus = density * (1 + sense * beta) / 2
        minus = density - plus
        assert min(plus, minus) >= 0
        rows.append((radius, plus + minus, speed * (plus - minus),
                     speed**2 * (plus + minus)))
    return rows


def vector_field(point, currents):
    nodes, weights = np.polynomial.legendre.leggauss(32)
    field = np.zeros(3)
    for radius, current in zip((1, 2), currents):
        corners = np.array([[-radius, -radius, 0.], [radius, -radius, 0.],
                            [radius, radius, 0.], [-radius, radius, 0.]])
        for start, end in zip(corners, np.roll(corners, -1, axis=0)):
            half_edge = (end - start) / 2
            dl = np.linalg.norm(point - (start + end) / 2 - nodes[:, None] * half_edge, axis=1)
            field += current * half_edge * np.dot(weights, 1 / dl)
    return field


def compute():
    speed = Fraction(1, 10)
    signal = (1., -.25)
    samples = [np.array(p) for p in [(0.7, 0.2, 0.9), (-0.3, 1.4, 2.1), (2.4, -0.7, 0.4)]]
    reference = [vector_field(p, signal) for p in samples]
    assert all(np.linalg.norm(v) > 0.01 for v in reference)
    tests = []
    for n in range(-4, 5):
        beta = Fraction(n, 4)
        rows = streams(beta, speed)
        assert sum(8*r*u for r,u,_,_ in rows) == 12 / speed
        assert sum(8*r*r*j for r,_,j,_ in rows) == 0
        assert all(flux == density * speed**2 for _,density,_,flux in rows)
        currents = [s + float(row[2]) for s,row in zip(signal,rows)]
        for p, field in zip(samples, reference):
            assert np.allclose(vector_field(p, currents), (1+float(beta))*field, atol=2e-13)
        tests.append({"signed_fraction":str(beta),"total_response_multiplier":str(1+beta)})
    # Enumerate unequal resource allocations. Their trade-off has its peak at U1/U=2/3.
    allocations = [Fraction(k, 300) for k in range(301)]
    envelopes = [min(12*x/8, 12*(1-x)/4) for x in allocations]
    assert max(envelopes) == 1 and allocations[envelopes.index(1)] == Fraction(2, 3)
    # For a separately causal three-gap carrier, the integrated pipe-energy
    # certificate and the group-velocity limit are algebraically identical.
    for side, gap, coupling in ((1,4,Fraction(1,8)), (2,9,Fraction(1,8)), (3,7,Fraction(1,4))):
        physical_power = abs(coupling)*gap
        assert Fraction(12*side*physical_power, 3*gap) == 4*side*abs(coupling)
    return {"round":2433, "dimensions":"a=P=c=1 for the sample; v=1/10",
            "smallest_energy_inventory":str(12/speed),"inner_energy_fraction":"2/3",
            "outer_energy_fraction":"1/3","checked_partitions":len(allocations),
            "unequal_exterior_test_points":len(samples), "branches":tests}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = Path(__file__).with_name("independent_results.json")
    data = (json.dumps(compute(), ensure_ascii=False, indent=2) + "\n").encode()
    if args.check or out.exists():
        assert out.read_bytes() == data
    else:
        out.write_bytes(data)
    print("2433 independent", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
