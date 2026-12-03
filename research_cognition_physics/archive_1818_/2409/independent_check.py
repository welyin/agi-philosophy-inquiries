"""Independent 2409: two-dot midpoint and partner exchange after a thermal contact."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def close(x, y):
    np.testing.assert_allclose(x, y, atol=3e-12, rtol=0)


def ln_partition(x):
    return math.log1p(2*math.exp(-x))


def conditional_entropy(x):
    y = 2*math.exp(-x)
    return ln_partition(x) + x*y/(1+y)


def midpoint(e2, interaction, temperature):
    return temperature * (
        math.log(2) + ln_partition((e2+interaction)/temperature)
        - ln_partition(e2/temperature)
    )


def two_dots():
    # Energies expressed as k_B*mK, physical T in mK. U=520 mK is an example.
    energy = 520.
    cases = {}
    for name, e2 in (("empty_both_endpoints", 520.), ("moving_one_spin", -260.),
                     ("first_charge_degenerate", 0.), ("second_charge_degenerate", -520.)):
        t = 52.
        slope = math.log(2) + conditional_entropy((e2+energy)/t)-conditional_entropy(e2/t)
        dt = 1e-3
        fd = (midpoint(e2, energy, t+dt)-midpoint(e2, energy, t-dt))/(2*dt)
        assert abs(slope-fd) < 1e-9
        secant = (midpoint(e2, energy, 73.)-midpoint(e2, energy, t))/(73.-t)
        cases[name] = [round(slope,9), round(secant,9)]
    return cases


def pair_state(p):
    psi = np.array([math.sqrt(1-p), 0, 0, -1j*math.sqrt(p)])
    return np.outer(psi, psi.conj())


def one_collision(rho, p, eta):
    # Genuine charge exchange on A and fresh thermal load C, R stays in place.
    xy = np.eye(8, dtype=complex)
    for r in range(2):
        indices = [2*r+1, 4+2*r]
        xy[np.ix_(indices, indices)] = [
            [math.sqrt(1-eta), -1j*math.sqrt(eta)],
            [-1j*math.sqrt(eta), math.sqrt(1-eta)]]
    # R=0 carries one quantum, so the two original pair amplitudes occupy one shell.
    charge = np.diag([(i >> 2) + (1-((i >> 1) & 1)) + (i & 1) for i in range(8)])
    close(xy@charge, charge@xy)
    joint = xy @ np.kron(rho, np.diag([1-p,p])) @ xy.conj().T
    return np.trace(joint.reshape(4, 2, 4, 2), axis1=1, axis2=3)


def two_copy_exchange(rho):
    # Both sites must see unlike copies. The same-site swaps then exchange copies.
    op = np.zeros((16,16))
    for i in range(4):
        for j in range(4):
            if i ^ j == 3:
                op[4*j+i, 4*i+j] = 1
    return np.trace(op@np.kron(rho,rho)).real


def partner():
    p, eta = .25, .5
    rho = pair_state(p)
    hidden = rho.copy()
    dephase_sign = np.diag([1, 1, -1, -1])
    out = []
    for m in range(6):
        if m:
            rho = one_collision(rho, p, eta)
            hidden = one_collision(hidden, p, eta)
            hidden = (hidden+dephase_sign@hidden@dephase_sign)/2
        keep = (1-eta)**m
        cross = p*(1-p)*(1-keep)
        prob = np.diag(rho).real
        close(prob[1:3], [cross, cross])
        close(prob, np.diag(hidden).real)
        close(prob[2:].sum(), p)
        swap = two_copy_exchange(rho)
        close(swap, 2*p*(1-p)*keep)
        threshold = 2*prob[1]*prob[2]
        partial_transpose = rho.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
        negativity = -np.minimum(np.linalg.eigvalsh(partial_transpose), 0).sum()
        close(negativity, max(0, math.sqrt(p*(1-p)*keep)-cross))
        if m:
            close(two_copy_exchange(hidden), 0)
        out.append([m, round(swap,9), round(threshold,9), round(negativity,9)])
    return out


def run():
    return {
        "primary_source_double_dot": "https://arxiv.org/html/2605.03876v1",
        "paper_reported_temperature_mK": [52,73],
        "paper_reported_delta_temperature_mK_and_uncertainty": [21,2],
        "weak_limit_counting_green_black_red_peak_final_in_kB":
            [[round(math.log(2),9), 0],
             [round(math.log(5/3),9), round(math.log(2/3),9)],
             [round(math.log(4),9), round(math.log(3),9)]],
        "illustrative_weak_limit_U_over_kB_mK_not_a_fitted_device_number": 520,
        "theoretical_derivative_at_52_vs_two_temperature_secant_at_52_73": two_dots(),
        "round1957_r_and_independent_per_contact_exchange_probability": [.25,.5],
        "number_contacts_two_copy_W_threshold_and_negativity": partner(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = (json.dumps(run(), indent=2, allow_nan=False)+"\n").encode()
    path = HERE/"independent_results.json"
    if args.check:
        if path.read_bytes() != payload:
            raise SystemExit("independent_results.json differs")
    else:
        with path.open("xb") as file:
            file.write(payload)
    print("2409 independent", hashlib.sha256(payload).hexdigest()[:12])

