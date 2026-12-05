"""Follow the actual retired bath, then read a position probe on the singlet shell."""

import argparse
import hashlib
import json
import math
import runpy
from fractions import Fraction
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def close(a, b):
    np.testing.assert_allclose(a, b, atol=3e-11, rtol=0)


def source():
    collision = runpy.run_path(str(HERE / CFG["previous_collision"]))
    calorimeter = runpy.run_path(str(HERE / CFG["previous_calorimeter"]))
    success, failures = collision["load_data_gate"]()
    gate = calorimeter["energy_gate"](5)
    report, _, _ = collision["statistics"](False, success, failures, gate, calorimeter["H"])
    mass = [Fraction(s) for s in report["conditional_failure_heat"]]
    signed = [Fraction(s) for s in report["conditional_failure_signed_XXXX_by_heat"]]
    joint = [[(p+w)/2, (p-w)/2] for p, w in zip(mass, signed)]
    assert joint[2] == [Fraction(9, 32), Fraction(1, 32)]
    assert all(sum(row[j] for row in joint) == Fraction(1, 2) for j in range(2))
    return joint


def physical_contact():
    old = runpy.run_path(str(HERE / CFG["previous_contact"]))
    singlets = runpy.run_path(str(HERE / CFG["original_singlets"]))
    routes = old["embed_pairs"](singlets)
    base = routes[4, 5]
    fixed = base @ base.conj().T / 2
    star = [v for (i, j), v in routes.items() if j == 5]
    mixed = sum(v @ v.conj().T for v in star) / (2*len(star))
    close(mixed, np.eye(5)/5)
    rho4 = np.diag([.5, .5, 0, 0, 0, 0, 0])
    u = old["contact"](base, math.pi/2)
    for occupied in (0, 1):
        rho_out, spent = old["effective"]([u], occupied, rho4)
        close(np.trace(rho_out[2:, 2:]), occupied)
        close(spent, np.diag([1., 0.]))
        if occupied:
            close(rho_out[2:, 2:], fixed)
    reverse = []
    for rho6 in (fixed, mixed):
        state = np.zeros((7, 7), complex)
        state[2:, 2:] = rho6
        final, paid = old["effective"]([u.conj().T], 0, state)
        value = np.trace(final[:2, :2]).real
        close(value, paid[1, 1])
        reverse.append(value)
    close(reverse, [1., .4])
    projectors = [v @ v.conj().T for v in star]
    gram = [[np.trace(a @ b).real for b in projectors] for a in projectors]
    close(gram, 1.5*np.eye(5)+.5)
    weights = np.arange(1., 6.)/15
    trial = sum(w*p for w, p in zip(weights, projectors))/2
    receipts = np.array([np.trace(p @ trial).real for p in projectors])
    close(receipts, .25+.75*weights)
    close(receipts[-1], 2-sum(receipts[:-1]))
    deficit = (math.log(5)-entropy(np.linalg.eigvalsh(trial)))/2
    lower = max((receipts-.4)**2)
    upper = .5*math.log1p((10/3)*sum((receipts-.4)**2))
    assert lower <= deficit <= upper
    # The singlet convention gives real pair projectors. A positive state
    # outside the classical route mixture can hide imaginary coherence.
    for p in projectors:
        close(p.imag, 0.)
    hidden = np.eye(5, dtype=complex)/5
    hidden[0, 1], hidden[1, 0] = .2j, -.2j
    close(np.linalg.eigvalsh(hidden), [0., .2, .2, .2, .4])
    close([np.trace(p @ hidden) for p in projectors], [.4]*5)
    return reverse, {"trial_weights": list(weights), "fixed_cold_return": list(receipts),
                     "deficit_lower_value_upper_nats": [lower, deficit, upper],
                     "invisible_coherence_all_cold_returns": [.4]*5,
                     "invisible_conditional_entropy_deficit_nats": math.log(2)/5}


def position():
    reader = runpy.run_path(str(HERE / CFG["previous_position_reader"]))
    products = reader["physical_spins"]()
    idx = CFG["chosen_slot_zero_based"]
    material = sum(products[idx, j] for j in range(6) if j != idx)
    close(material, -.75 * reader["P6"])
    hopping = np.array([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
    joint = np.kron(reader["HOP"]*hopping, np.eye(7))
    joint += np.real(np.kron(np.diag([0., 1., 0.]), reader["LAMBDA"]*material))
    energy, basis = np.linalg.eigh(joint)
    amplitudes = (basis*np.exp(-1j*reader["TIME"]*energy)) @ basis.conj().T
    probabilities = []
    for j in range(3):
        block = amplitudes[7*j:7*(j+1), :7]
        # Every position outcome is scalar on each shape space, including coherences
        # with an isolated reference in that sector. This permits same-shell repeats.
        close(block, block[0, 0]*reader["P4"] + block[2, 2]*reader["P6"])
        probabilities.append([abs(block[0, 0])**2, abs(block[2, 2])**2])
    probs = np.asarray(probabilities).T
    close(probs[0], [0, 0, 1])
    close(probs.sum(axis=1), [1, 1])
    close(probs[1, 0], reader["continuum_return"](-2))
    return probs


def ticket_error(q_joint, n, p0, p1):
    error = 0.
    equivocation = 0.
    for mass0, mass1 in q_joint:
        for k in range(n+1):
            likelihood0 = p0**k*(1-p0)**(n-k)
            likelihood1 = p1**k*(1-p1)**(n-k)
            first, second = float(mass0)*likelihood0, float(mass1)*likelihood1
            mult = math.comb(n, k)
            error += mult*min(first, second)
            if first and second:
                total = first + second
                equivocation += mult*total*entropy([first/total, second/total])
    return error, equivocation


def entropy(prob):
    return -sum(x*math.log(x) for x in prob if x > 0)


def run():
    q_joint = source()
    reverse, shape_test = physical_contact()
    probs = position()
    hit = probs[1, 0] + probs[1, 1]
    rows = {}
    for n in CFG["probe_counts"]:
        fixed, h_fixed = ticket_error(q_joint, n, 0., hit)
        uniform, h_random = ticket_error(q_joint, n, 2*hit/3, hit)
        only_position, _ = ticket_error([(.5, .5)], n, 0., hit)
        close(fixed, (1-hit)**n/32)
        if n < 6:
            close(uniform, 1/32)
        if n == 6:
            close(1/32-uniform, hit**6*(1-9*(2/3)**6)/32)
        rows[n] = {"addressed_error": fixed, "random_unreported_error": uniform,
                   "addressed_without_heat_error": only_position,
                   "addressed_full_gate_F": .5 + (1-fixed)/4,
                   "conditional_sign_entropy_addressed_then_uniform_nats": [h_fixed, h_random]}
    base = entropy([.5, .5])
    sf = entropy([.25]*4)
    sr = entropy([.25, .25]+[.1]*5)
    beta_q = math.log(2.5)/2
    close(sr-sf, beta_q)
    # Two independent root runs, two actual failures, and Q=0 for both.
    pair_eligible = (Fraction(CFG["root_qualification"])*Fraction(1, 2)*sum(q_joint[2]))**2
    striking = [hit/10, hit/100]
    return {
        "conditional_failure_q_minus2_to2_by_b": [[str(x) for x in row] for row in q_joint],
        "position_sender_midpoint_receiver": {"four_added_slot": [0, 0, 1],
                                               "six_added_slot": list(probs[1])},
        "click_on_occupied_slot": hit,
        "repeated_probe_counts_given_failure": rows,
        "first_uniform_gain": 1/32-rows[6]["random_unreported_error"],
        "single_address_max_equal_prob_error_for_positive_gain": hit/10,
        "six_random_all_click_max_equal_prob_error_for_positive_gain":
            (hit-9**(1/6)*2*hit/3)/(1+9**(1/6)),
        "sufficient_each_hypothesis_TV_for_certain_6_vs_5_gain": (1/32-rows[6]["random_unreported_error"])/2,
        "q0_pair_geometry_click_negative_XXXX": {
            "qualified_joint_probabilities_same_then_crossed": striking,
            "qualified_difference": striking[0]-striking[1],
            "per_two_supplied_roots_probability_eligible": str(pair_eligible),
            "per_two_supplied_roots_rate_difference": float(pair_eligible)*(striking[0]-striking[1])},
        "conditional_failure_energy_in_bath_gap_units": {
            "upstream_net_heat_mean": .5, "shell_mean_gain": .5,
            "sealed_second_slot_mean_energy": .5, "routed_first_slot_after": 0,
            "battery_mean_change_upstream": -.5},
        "entropy_nats_given_failure": {
            "fixed_then_random_routes_delta_S": [sf-base, sr-base],
            "reference_beta_times_mean_shell_gain": beta_q,
            "delta_S_conditioning_on_b": [0., beta_q],
            "delta_S_conditioning_on_b_and_route": [0., 0.],
            "held_out_fixed_cold_contact_return_given_six": list(reverse)},
        "shape_from_independent_cold_contacts": shape_test
    }


def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), 12)
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = clean(run())
    blob = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    target = HERE / "results.json"
    if args.check:
        assert json.loads(target.read_bytes()) == result, "stored numbers differ"
    else:
        with target.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(blob)
    print("2040", hashlib.sha256(blob.encode()).hexdigest()[:12])
