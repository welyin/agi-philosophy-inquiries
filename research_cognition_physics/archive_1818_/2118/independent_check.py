"""Finite two-carrier reference at one accelerated observer's answer deadline."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
PAULI = (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]))
S = np.array([0, 1, -1, 0], dtype=complex) / np.sqrt(2)
BASIS = np.column_stack([S, *(np.kron(p, I) @ S for p in PAULI)])
PROJECTORS = [np.outer(v, v.conj()) for v in BASIS.T]


def rotations():
    group = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1, 1], repeat=3):
            r = np.eye(3)[list(perm)] @ np.diag(signs)
            if np.linalg.det(r) > 0:
                group.append(r)
    assert len(group) == 24
    np.testing.assert_allclose(sum(group), np.zeros((3,3)), atol=1e-12)
    return group


def spin_pair_rotation(r):
    block = np.eye(4)
    block[1:, 1:] = r
    return BASIS @ block @ BASIS.conj().T


def fractions(x):
    return str(Fraction(float(x)).limit_denominator(10000))


def h(p):
    if p <= 1e-14 or p >= 1-1e-14:
        return 0.
    return -p*math.log2(p) - (1-p)*math.log2(1-p)


def test_route(axis, group):
    rel = (I - 1j * PAULI[axis]) / np.sqrt(2)
    relative = np.kron(rel, I)
    states = []
    rates = []
    for template in PROJECTORS:
        before = relative @ template @ relative.conj().T
        after = sum(u @ before @ u.conj().T for u in group) / len(group)
        f = np.trace(PROJECTORS[0] @ after).real
        np.testing.assert_allclose(after, f*PROJECTORS[0]+(1-f)*(np.eye(4)-PROJECTORS[0])/3,
                                   atol=2e-14)
        for leg in (0,1):
            np.testing.assert_allclose(after.reshape(2,2,2,2).trace(axis1=leg,axis2=leg+2),
                                       I/2, atol=2e-14)
        states.append(after)
        rates.append(float(f))
    np.testing.assert_allclose(sum(rates), 1., atol=2e-14)
    difference = states[0] - states[2]  # the operational source word uses S or T_y
    distance = np.abs(np.linalg.eigvalsh(difference)).sum()/2
    np.testing.assert_allclose(distance, abs(rates[0]-rates[2]), atol=2e-14)
    chi = h((rates[0]+rates[2])/2) - (h(rates[0])+h(rates[2]))/2
    eta = .75
    return {"clicks_order_S_Tx_Ty_Tz": list(map(fractions,rates)),
            "held_out_Ty_prediction":fractions(1-rates[0]-rates[1]-rates[3]),
            "D_both_present":fractions(distance), "success_both_present":fractions((1+distance)/2),
            "forced_reply_by_deadline":fractions((1+eta*distance)/2),
            "no_answer_is_failure_by_deadline":fractions(eta*(1+distance)/2),
            "deadline_information_bits":round(eta*chi,9)}


def evaluate():
    np.testing.assert_allclose(BASIS.conj().T @ BASIS, np.eye(4), atol=1e-14)
    group = [spin_pair_rotation(r) for r in rotations()]
    # Identity and three relative half-turns realise the four extreme click rows.
    for i, v in enumerate([I, *PAULI]):
        a = np.kron(v, I)
        clicks = [np.trace(PROJECTORS[0] @ a @ p @ a.conj().T).real for p in PROJECTORS]
        np.testing.assert_allclose(clicks, np.eye(4)[i], atol=1e-14)
    route_x = test_route(0, group)
    route_y = test_route(1, group)
    source = json.loads((HERE.parent/"2112"/"results.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose(source["trigger_prob_by_local_phase_in_pi"]["0.5"], .5)
    by_stock = {}
    for name, info in source["original_four_packet_trials"].items():
        ready = Fraction(info["enough_for_both_working_children"])
        by_stock[name] = {"ready":str(ready),
                          "ready_and_correct_forced_response_x":str(ready*Fraction(route_x["forced_reply_by_deadline"])),
                          "ready_and_correct_forced_response_y":str(ready*Fraction(route_y["forced_reply_by_deadline"]))}
    return {"finite_common_rotations":len(group), "timely_reference_probability":"3/4",
            "relative_quarter_turn_about_x":route_x, "relative_quarter_turn_about_y":route_y,
            "by_four_packet_stock_before_extra_link_losses":by_stock}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    data = json.dumps(evaluate(), indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    path = HERE/"independent_results.json"
    if checking:
        if data != path.read_text(encoding="utf-8"):
            raise SystemExit("independent result mismatch")
    else:
        path.write_text(data, encoding="utf-8")
    print(hashlib.sha256(data.encode("utf-8")).hexdigest()[:12])


if __name__ == "__main__":
    main()
