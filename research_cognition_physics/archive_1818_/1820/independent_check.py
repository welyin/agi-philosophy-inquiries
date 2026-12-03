"""Independently bound physical site counts by integer arithmetic on both Dirac chiralities."""
import argparse
from fractions import Fraction as F
import json
from math import factorial
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
SPEC = json.loads((HERE / "inputs.json").read_bytes())
N = SPEC["cycle_sites"]
ELL = F(SPEC["spacing"])
NU = F(SPEC["bond_gain"])
TIME = F(SPEC["time"])
SCALE = 128
ORDER = 20
BASE_HOP = SCALE / (2*ELL)
BOND_HOP = NU * BASE_HOP
assert (N, TIME, BASE_HOP, BOND_HOP) == (65, F(1, 8), 260, 91)


def integer_powers(direction, d, active):
    """Vectors (-128 i H)^k |uniform,+X>; the common normalization is omitted."""
    real, imag = [1]*(2*N), [0]*(2*N)
    out = [(real, imag)]
    for _ in range(ORDER):
        next_real, next_imag = [], []
        for g in range(2):
            start, other, z = g*N, (1-g)*N, 1-2*g
            for site in range(N):
                i = start + site
                left, right = start+(site-1) % N, start+(site+1) % N
                def hop(a):
                    value = int(BASE_HOP)*(a[left]-a[right])
                    if active and site in (0, 1):
                        value += (2*site-1)*z*int(BOND_HOP)*a[start+1-site]
                    return direction*value
                next_real.append(hop(real) - SCALE*(imag[other+site]-d*z*imag[i]))
                next_imag.append(hop(imag) + SCALE*(real[other+site]-d*z*real[i]))
        real, imag = next_real, next_imag
        out.append((real, imag))
    return out


def bilinear(a, b):
    """Real part of <a|(P0-P1)|b> before state normalization."""
    return sum((1-2*j)*(a[0][g*N+j]*b[0][g*N+j] + a[1][g*N+j]*b[1][g*N+j])
               for g in range(2) for j in (0, 1))


def coefficient(powers, index):
    total = sum(F(bilinear(powers[k], powers[index-k]), factorial(k)*factorial(index-k))
                for k in range(index+1))
    return total / (2*N*SCALE**index)


def value(powers):
    # With TIME=1/8 the following common denominator is exact at every step.
    factor = SCALE*TIME.denominator
    assert TIME.numerator == 1
    acc = [list(row) for row in powers[0]]
    denominator = 1
    for k, term in enumerate(powers[1:], 1):
        denominator *= k*factor
        for part in (0, 1):
            acc[part] = [k*factor*p + q for p, q in zip(acc[part], term[part])]
    return F(bilinear(acc, acc), 2*N*denominator**2)


def decimal_box(center, error, places=13):
    scale = 10**places
    lo = ((center-error)*scale).__floor__()
    hi = ((center+error)*scale).__ceil__()
    def text(integer):
        sign = "-" if integer < 0 else ""
        left, right = divmod(abs(integer), scale)
        return f"{sign}{left}.{right:0{places}d}"
    return [text(lo), text(hi)]


def calculate():
    cap = F(7)
    assert 2 + 1/ELL + NU/(2*ELL) < cap
    amplitude_tail = (cap*TIME)**(ORDER+1) / factorial(ORDER+1)
    error = 2*amplitude_tail + amplitude_tail**2
    outcomes = {}
    for sign in (1, -1):
        for d in (-1, 0, 1):
            powers = integer_powers(sign, d, active=True)
            outcomes[sign, d] = (value(powers), [coefficient(powers, k) for k in range(4)])
    for d in (-1, 0, 1):
        assert outcomes[1, d][0] == -outcomes[-1, d][0]
        assert value(integer_powers(-1, d, active=False)) == 0
    q = F(3, 4)
    position_delta = q*(outcomes[1,1][0] - outcomes[1,-1][0])
    coefficients = [q*(a-b) for a, b in zip(outcomes[1,1][1], outcomes[1,-1][1])]
    assert coefficients == [0, 0, 0, q*16*NU/(6*N*ELL)]
    # Cross-check with the main author's separate finite lattice, including both spin components.
    main = runpy.run_path(str(HERE / "check.py"))
    for (sign, d), (approx, _) in outcomes.items():
        psi = np.ones((2,2,N), complex) / np.sqrt(4*N)
        psi[:, 1] *= sign
        final = main["evaluate"](main["series"](0, d, psi, main["EPS"], main["NU"]), float(TIME))
        measured = (abs(final[:,:,0])**2 - abs(final[:,:,1])**2).sum()
        np.testing.assert_allclose(measured, float(approx), atol=2e-15, rtol=0)
    return {"round": 1820, "normalization": "signed expectation P(site0)-P(site1)",
            "grid_sites": N, "state_order": ORDER, "matrix_scale": SCALE,
            "one_branch_amplitude_tail_upper_bound": float(amplitude_tail),
            "conditioned_plus_site_observable": {str(d): decimal_box(outcomes[1,d][0], error) for d in (-1,0,1)},
            "r1_full_vs_no_exchange_plus_chirality": decimal_box(position_delta, 2*q*error),
            "r1_full_vs_no_exchange_minus_chirality": decimal_box(-position_delta, 2*q*error),
            "taylor_coefficients_of_plus_difference_0_to_3": list(map(str, coefficients)),
            "r0_full_vs_no_exchange_plus_chirality": decimal_box(-position_delta/3, 2*q*error/3),
            "per_preparation_TV_strictly_below_certifies_nonzero": decimal_box(position_delta/4, q*error/2),
            "chirality_selective_competitor_minus_contrast": 0,
            "full_spin_implementation_cross_checks": len(outcomes)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    out = calculate()
    result_file = HERE / "independent_results.json"
    if args.check:
        if json.loads(result_file.read_bytes()) != out:
            raise SystemExit("Independent signed site bounds changed")
        print("PASS 1820 independent: exact two-chirality position test on the shared 65-site material")
    else:
        result_file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
