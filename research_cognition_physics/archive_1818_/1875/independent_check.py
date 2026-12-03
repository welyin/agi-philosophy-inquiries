"""1875: Dirac-vacuum spectators, charged replacement and its resource bounds."""
import argparse
from fractions import Fraction
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[1]/"archive_1290_1307"/"1303"


def residual(array, target):
    err = float(np.max(np.abs(array-target)))
    if err > 2e-12:
        raise AssertionError(f"matrix witness failed: {err}")


def dirac_pair_check(mu):
    # Reflection-paired integration nodes check the exact integrand cancellation.
    zeta = np.array([1, 1])/math.sqrt(2)
    sx = np.array([[0, 1], [1, 0]])
    sy = np.array([[0, -1j], [1j, 0]])
    sz = np.diag([1, -1])
    labels = np.arange(3)
    U = np.exp(2j*np.pi*np.outer(labels, labels)/3)/math.sqrt(3)
    mass = mu*(U@(np.diag(labels+1))@U.conj().T)
    for x, y, z in [(1., 2., -3.), (.023, -.13, .33), (.002, .003, .005)]:
        compressed = np.zeros((3, 3), dtype=complex)
        hcompressed = compressed.copy()
        for k in [x, -x]:
            sigma = k*sx + y*sy + z*sz
            free = np.kron(sigma, np.eye(3))
            off = np.kron(np.eye(2), mass)
            h = np.block([[-free, off], [off, free]])
            vals, vec = np.linalg.eigh(h)
            P = vec[:, vals<0]@vec[:, vals<0].conj().T
            v = np.vstack([np.zeros((6, 3)), np.kron(zeta[:, None], np.eye(3))])
            compressed += v.conj().T@P@v/2
            hcompressed += v.conj().T@h@v/2
        residual(compressed, np.eye(3)/2)
        residual(hcompressed, 0)


def fock_swap_check():
    # A two-flavour marginal includes its true sea partners and a Bell-linked donor.
    n, d = 6, 2
    swap = np.eye(n)
    for i in range(d):
        j = i+2*d
        swap[i, i] = swap[j, j] = 0
        swap[i, j], swap[j, i] = 1, -1
    out = np.zeros((4, 4, 4, 2), dtype=complex)
    for logical in (0, 1):
        cols = np.zeros((n, 3))
        for i in range(d):
            cols[i, i] = cols[d+i, i] = 1/math.sqrt(2)
        cols[2*d+logical, 2] = 1
        cols = swap@cols
        for occ in combinations(range(n), 3):
            masks = [sum(1 << (i%2) for i in occ if i//2 == b) for b in range(3)]
            out[tuple(masks)+(logical,)] = np.linalg.det(cols[list(occ)])/math.sqrt(2)
    fr = out.transpose(0, 3, 1, 2).reshape(8, -1)
    expected = np.zeros((4, 2))
    expected[1, 0] = expected[2, 1] = 1/math.sqrt(2)
    residual(fr@fr.conj().T, np.outer(expected.ravel(), expected.ravel()))
    debt = out.transpose(2, 0, 1, 3).reshape(4, -1)
    residual(debt@debt.conj().T, np.eye(4)/4)


def shape_cost(a):
    # E[(1-cos z)^j] from angular averages; no cancellation of nearby unit overlaps.
    points, weights = np.polynomial.legendre.leggauss(112)
    u = (points+1)/2
    w = weights*u*u*np.exp(-2/(1-u*u))
    w /= w.sum()
    r = a*u
    first = np.zeros_like(r)
    second = np.zeros_like(r)
    for k in range(1, 8):
        coef = (-1)**k*r**(2*k)/math.factorial(2*k+1)
        first -= coef
        second += (2**(2*k-1)-2)*coef
    m, m2 = w@first, w@second
    c = 1-2*m+m2
    return math.sqrt((m2-m*m)/c)


def bounds(d, a):
    # Bessel in the three flavour directions and Fourier normalization in R^3.
    energy = .75*d*(9*math.pi*(d/3)/2)**(1/3)/a
    return {"mode_count": d, "field_source_rank_for_fixed_pure_input": 2**d,
            "old_occupation_binomial_counts": [math.comb(d, k) for k in range(d+1)],
            "old_field_number_mean": d/2, "new_source_number": 1,
            "bank_mean_number_gain": d/2-1,
            "memory_entropy_bits_in_outgoing_bank": d,
            "energy_lower_in_1303_units": energy}


def calculate():
    old = json.loads((OLD/"results.json").read_text(encoding="utf-8"))
    a = float(Fraction(old["exact_uniform_certificate"]["a"]))
    mu = float(Fraction(old["exact_uniform_certificate"]["mu"]))
    dirac_pair_check(mu)
    fock_swap_check()
    leak = shape_cost(a)
    return {"inputs": {"a": a, "mu": mu, "assumed_clean_bank_particles": 1},
            "contracts": {str(d): bounds(d, a) for d in (3, 6, 9)},
            "one_off_mode_vs_two_signs": {
                "single_particle_out_of_plane_norm": leak,
                "residual_mode_normalization_gain": 1/leak,
                "new_orthogonal_spatial_lines": 1, "new_flavour_modes": 3,
                "extra_three_mode_field_energy_lower": bounds(3,a)["energy_lower_in_1303_units"],
                "prob_any_extra_occupied_if_kept_as_sea": 7/8,
                "prob_any_extra_occupied_after_perfect_swap": 0,
                "prob_any_extra_occupied_after_uniform_0p1rad_swap_error":
                1-(1-.5*math.sin(.1)**2)**3,
                "prob_two_all_empty_under_untouched_sea": 1/64},
            "rank_obstruction": {"target_six_clean_bank_of_five_trace_distance_lower": .5,
            "target_nine_clean_bank_of_six_trace_distance_lower": 7/8},
            "numerical_witnesses": ["original three-mass Dirac reflection pairs",
                                    "number-preserving exterior-power exchange and unknown partner"]}


def tidy(x):
    if isinstance(x, dict):
        return {key: tidy(val) for key, val in x.items()}
    if isinstance(x, list):
        return [tidy(v) for v in x]
    return float(f"{x:.12g}") if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    obj = tidy(calculate())
    target = HERE/"independent_results.json"
    if args.check:
        if obj != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("independent results differ")
    else:
        target.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print("1875 independent", hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:12])
