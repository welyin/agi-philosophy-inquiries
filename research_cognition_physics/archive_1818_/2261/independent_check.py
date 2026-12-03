"""Check directional counts for one reciprocal four-fermion reaction on named modes."""
import argparse
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
import json
from math import exp, log, prod, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORDS = list(product((0, 1), repeat=4))
FORWARD = (1, 1, 0, 0)
REVERSE = (0, 0, 1, 1)


def product_law(singles):
    return {word: prod(p if bit else 1 - p for bit, p in zip(word, singles))
            for word in WORDS}


def parity(word):
    return (-1) ** sum(word)


def shifted(base, shift):
    return {w: p + shift * parity(w) for w, p in base.items()}


def marginal(law, indices):
    result = {}
    for word, p in law.items():
        key = tuple(word[i] for i in indices)
        result[key] = result.get(key, 0) + p
    return result


def close(x, y, tol=3e-13):
    return abs(x - y) < tol


def check_reductions(p, q, max_order):
    for order in range(1, max_order + 1):
        for indices in combinations(range(4), order):
            left, right = marginal(p, indices), marginal(q, indices)
            assert all(close(left[k], right[k]) for k in left)


def rounded(x):
    return round(float(x), 12)


def directional_example(singles):
    base = product_law(singles)
    lo = -min(base[w] for w in WORDS if parity(w) == 1)
    hi = min(base[w] for w in WORDS if parity(w) == -1)
    endpoints = []
    for shift in (lo, 0, hi):
        law = shifted(base, shift)
        check_reductions(base, law, 3)
        assert close(sum(law.values()), 1) and min(law.values()) >= -1e-15
        f, r = law[FORWARD], law[REVERSE]
        assert close(f - r, base[FORWARD] - base[REVERSE])
        endpoints.append({"shift": rounded(shift), "traffic_before_thinning": rounded(f+r),
                          "signed_forward_minus_reverse": rounded(f-r),
                          "forward_over_reverse": rounded(f/r) if r else None})
    return endpoints


def calculation():
    model = json.loads((HERE / "inputs.json").read_bytes())
    ids = [model["labels"].index(i) for i in ("e_R", "u", "L_e", "q")]
    for key in ("hypercharge_sixths", "three_times_baryon_charge"):
        z = [model[key][i] for i in ids]
        assert sum(z[:2]) == sum(z[2:])
    for a, b, c, d in WORDS:
        assert (a*b*(1-c)*(1-d) - c*d*(1-a)*(1-b)
                == a*b-c*d-a*b*c-a*b*d+a*c*d+b*c*d)

    # All Delta_i and hypercharge zero. Set r=1 only as a tangent coordinate.
    q, h = F(33, 962), F(45, 962)
    assert 82*q + 4*h == 3 and 52*q + 26*h == 3
    ell_e = 2*q-F(1, 2)
    ell_mu = (4*q+h)/3
    assert 9*q+ell_e+2*ell_mu == 0
    affinity = 1 + h - ell_e
    assert 24*q + 14*h == affinity
    assert 6*affinity == F(model["reference_inverse_susceptibility_T2"])

    half = product_law([F(1, 2)]*4)
    third_shift = {w: p+F(1, 32)*(-1)**sum(w[:3]) for w,p in half.items()}
    check_reductions(half, third_shift, 2)
    assert third_shift[FORWARD]-third_shift[REVERSE] == F(1, 16)

    # Weak-sphaleron/hypercharge equilibrated singles to leading order; four
    # narrow reaction cells have identical positive kinetic energy T log(3).
    alpha = log(1.01)
    qchem = alpha/24
    ell_other = -9*qchem/2
    potentials = dict(q=qchem, u=qchem, d=qchem, L_e=0, L_mu=ell_other,
                      L_tau=ell_other, e_R=alpha, mu_R=ell_other, tau_R=ell_other, H=0)
    ys = zip(model["labels"], model["susceptibility_units_T2_over_6"],
             model["hypercharge_sixths"])
    assert close(sum(potentials[l]*k*y for l,k,y in ys), 0)
    assert close(9*qchem + 2*ell_other, 0)
    singles = [1/(1+3*exp(-potentials[k])) for k in ("e_R","u","L_e","q")]
    near = directional_example(singles)
    assert close(near[1]["forward_over_reverse"], 1.01, 1e-11)
    assert near[0]["forward_over_reverse"] > near[1]["forward_over_reverse"] > near[2]["forward_over_reverse"]

    # A phase-resolved coherent intervention. Basis rows/columns are F, R.
    t = .25
    amp_stay, amp_flip = sqrt(1-t), -1j*sqrt(t)
    p_end_eR = []
    for phase in [1j, -1j]:
        f = (amp_stay+amp_flip*phase)/sqrt(2)
        r = (amp_flip+amp_stay*phase)/sqrt(2)
        assert close(abs(f)**2+abs(r)**2, 1)
        p_end_eR.append(rounded(abs(f)**2))

    n = 1000
    no_count_upper = 1-.05**(1/n)
    certified_eligibility, collision_t, reporting = .125, .5, .8
    return {
        "coefficient_T_squared_inverse_susceptibility_leading": str(6*affinity),
        "zero_Delta_tangent_q_and_H_over_r": [str(q),str(h)],
        "at_equal_positive_energy_zero_chemical_potentials": directional_example([F(1,4)]*4),
        "engineered_half_occupation_cells": directional_example([F(1,2)]*4),
        "twobody_fixed_example_net_before_thinning": ["0","1/16"],
        "near_equilibrium_four_occupation_means": [rounded(v) for v in singles],
        "same_triples_near_equilibrium_extrema_and_product": near,
        "coherent_output_eR_plus_i_minus_i_at_t_one_fourth": p_end_eR,
        "initial_number_measurement_then_output_eR": .5,
        "zero_in_1000_iid_one_sided_95_percent_per_opportunity": rounded(no_count_upper),
        "conditional_bad_fraction_upper_if_eligible_1_over_8_swap_half_efficiency_point8":
            rounded(no_count_upper/(certified_eligibility*collision_t*reporting)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calculation()
    content = (json.dumps(results, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_bytes() != content:
            raise SystemExit("independent results differ")
    else:
        path.write_bytes(content)
    print(sha256(content).hexdigest()[:12])


if __name__ == "__main__":
    main()
