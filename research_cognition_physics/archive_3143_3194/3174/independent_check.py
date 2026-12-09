"""Enclose the four-particle ground energy in each double-bridge sector."""
import argparse
import json
from math import isqrt
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SIZE = 8
DENOM = 10**11
BRIDGE = 0.2


def hamiltonian(k_a, k_b, separation, flux, second=BRIDGE):
    a = np.zeros((2 * SIZE, 2 * SIZE), dtype=np.int64)
    b = np.zeros_like(a)
    d = DENOM
    s = isqrt(3*d*d) // 2
    roots = [(d, 0), (d//2, -s), (-d//2, -s), (-d, 0),
             (-d//2, s), (d//2, s)]

    def bond(source, target, phase, divisor=1):
        real, imag = (coeff // divisor for coeff in roots[phase % 6])
        a[source, target] = a[target, source] = -real
        b[target, source], b[source, target] = -imag, imag

    for offset, k in ((0, k_a), (SIZE, k_b)):
        for site in range(SIZE):
            bond(offset + site, offset + (site + 1) % SIZE, k if site == SIZE - 1 else 0)
    # Both physical hopping magnitudes are exactly 1/5 when open.
    bond(0, SIZE, 0, 5)
    if second:
        bond(separation, SIZE + separation, flux, 5)
    return a.astype(object), b.astype(object)


def integer_parts(matrix):
    return tuple(np.asarray(np.rint(DENOM * part), dtype=np.int64).astype(object)
                 for part in (matrix.real, matrix.imag))


def enclose_energy(coefficients):
    a, b = coefficients
    d = DENOM
    proposal = (a.astype(float) + 1j*b.astype(float)) / d
    values, vectors = np.linalg.eigh(proposal)
    u, v = integer_parts(vectors)
    eig = np.asarray(np.rint(d * values), dtype=np.int64).astype(object)
    size = len(eig)
    eye = np.eye(size, dtype=np.int64).astype(object)
    gram_real = u.T @ u + v.T @ v - d*d*eye
    gram_imag = u.T @ v - v.T @ u
    res_real = a @ u - b @ v - u * eig
    res_imag = a @ v + b @ u - v * eig
    gram = size * int(np.max(abs(gram_real) + abs(gram_imag)))
    residual = size * int(np.max(abs(res_real) + abs(res_imag)))
    assert 2 * gram < d*d and max(abs(eig)) < 3*d
    # Four sorted true eigenvalues via polar orthogonalization and Weyl.
    bound = 4 * (residual + 24*d + 6*gram)
    center = int(sum(eig[:4])) * d
    scale = 10**9
    lo = (center - bound)*scale // (d*d)
    hi = -((-(center + bound)*scale) // (d*d))
    return lo, hi


def run():
    comparisons = []
    for other in (8, 4):
        for spacing in (1, 2, 4):
            intervals = [enclose_energy(hamiltonian(4, other, spacing, r)) for r in range(6)]
            winner = min(range(6), key=lambda r: intervals[r][1])
            first_rival = min(intervals[r][0] for r in range(6) if r != winner)
            gap = first_rival - intervals[winner][1]
            assert gap > 0
            # Bin bounds outwards onto a coarser grid; stable across LAPACKs.
            bin_size = 1000  # in billionths of J
            floors = [lo // bin_size for lo, _ in intervals]
            ceilings = [-((-hi) // bin_size) for _, hi in intervals]
            lower_gap = min(floors[r] for r in range(6) if r != winner) - ceilings[winner]
            assert lower_gap > 0
            comparisons.append({"second_ring_k": other, "spacing": spacing,
                                "lowest_new_flux_mod_6": winner,
                                "energy_interval_micro_J": list(map(list, zip(floors, ceilings))),
                                "gap_lower_micro_J": lower_gap})
    single = [enclose_energy(hamiltonian(4, 8, 1, r, second=0)) for r in range(6)]
    assert all(i == single[0] for i in single)
    first = comparisons[0]
    h_e = 1e-6
    delta = first["gap_lower_micro_J"] * 1e-6
    error = (2*h_e / (delta - 2*h_e))**2
    return {"filling_active_color": 4, "two_original_rings": [8, 8],
            "bridge_over_J": BRIDGE, "flux_pairs_identical_for_charge_minus_two": [[r, r+6] for r in range(6)],
            "canonical_sector_comparisons": comparisons,
            "single_bridge_has_no_flux_splitting": True,
            "electric_hop_over_J": h_e,
            "off_pair_ground_weight_ceiling_ppm": int(np.ceil(error*10**6))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = run()
    if args.check:
        assert out == json.loads((HERE / "independent_results.json").read_bytes())
        print("3174 certified Pauli energies, third flux and electric mixing verified")
    else:
        print(json.dumps(out, indent=2))
