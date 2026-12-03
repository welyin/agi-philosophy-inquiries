"""Independent calculation of memory coverage and a same-packet challenge."""
import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def close(actual, target):
    np.testing.assert_allclose(actual, target, rtol=0, atol=3e-13)


def weight_list(weights):
    return [str(x) for x in weights]


def populations(k):
    # A fresh physical two-root input has P(+) = 2/3, P(-) = 1/3.
    pn = F(1, 3)
    state = [F(1)] + [F(0)] * k
    snapshots = [state]
    for _ in range(k):
        nxt = [F(0)]*(k+1)
        for j, w in enumerate(state):
            nxt[0] += (1-pn)*w
            nxt[min(j+1, k)] += pn*w
        state = nxt
        snapshots.append(state)
    mixture = [sum(x[j] for x in snapshots)/(k+1) for j in range(k+1)]
    expected = [pn**j*(1+(k-j)*(1-pn))/(k+1) for j in range(k+1)]
    assert mixture == expected and sum(mixture) == 1
    for n, weights in enumerate(snapshots):
        assert sum(x > 0 for x in weights) == n+1
    return snapshots, mixture


def calculate():
    k = 8
    pn, q = F(1, 3), F(3, 8)
    snapshots, mix = populations(k)
    source = runpy.run_path(str(HERE.parent / "2009" / "independent_check.py"))
    leaf, _, _ = source["prepared_leaf_pairs"](1)
    one = source["block"](leaf, 1)
    packet = np.kron(one, one)
    close(np.linalg.norm(packet)**2, float(q*q))
    exchange = np.eye(9).reshape(3, 3, 3, 3).transpose(1, 0, 2, 3).reshape(9, 9)
    sectors = [(np.eye(9)+s*exchange)/2 for s in (1, -1)]
    omega = np.exp(2j*np.pi/3)
    single = np.diag([1, omega, omega**2])
    v = np.kron(single, single)
    close(v.conj().T @ v, np.eye(9))

    def actual_protocol(fault):
        kept = {(0, ""): packet}
        for _ in range(k+1):
            nxt = {}
            for (counter, history), data in kept.items():
                for sign, project, new_counter in zip("+-", sectors, (0, min(k, counter+1))):
                    new_data = project @ data
                    if np.linalg.norm(new_data) < 1e-13:
                        continue
                    if counter == k and fault:
                        new_data = v @ new_data
                    nxt[new_counter, history+sign] = new_data
            kept = nxt
        assert len(kept) == 2
        by_sign = {}
        for (_, history), data in kept.items():
            assert history == history[0]*(k+1)
            joint = abs(np.vdot(packet, v.conj().T @ data))**2
            by_sign[history[0]] = joint
        return by_sign

    good, bad = actual_protocol(False), actual_protocol(True)
    for sym in "+-":
        close(good[sym], 0)
    close(bad["+"], 0)
    close(bad["-"], float(q**4*pn**2))
    terminal_eligible = F(5, 9)*q**4
    independent_raw = pn**k*terminal_eligible
    # A weak flag is physically written to one new degenerate outgoing
    # cell; no interference between fired and unfired histories is assumed.
    eps = F(1, 1024)
    theta = math.asin(math.sqrt(eps))
    rot = np.eye(4)
    rot[0, 0] = rot[3, 3] = math.cos(theta)
    rot[0, 3] = -math.sin(theta)
    rot[3, 0] = math.sin(theta)
    close(rot.T @ rot, np.eye(4))
    close(rot[3, 0]**2, float(eps))
    weak_prob = pn*eps
    trials = math.ceil(math.log(.05)/math.log1p(-float(weak_prob)))
    assert 1-(1-float(weak_prob))**(trials-1) < .95
    assert 1-(1-float(weak_prob))**trials >= .95
    return {
        "streak_length": k, "memory_dimension": k+1,
        "joint_acceptance_per_two_original_roots": str(q*q),
        "memory_mixture_0_through_k": weight_list(mix),
        "reachable_dimension_by_step": [sum(x>0 for x in row) for row in snapshots],
        "latest_homogeneous_probe_hidden_weight": str(snapshots[-1][-1]),
        "min_mixture_weight": str(min(mix)),
        "stopped_first_k_negative_expected_qualified_calls": str((1-pn**k)/((1-pn)*pn**k)),
        "expected_raw_root_pairs_for_one_qualified_training_input": str(1/q**2),
        "independently_prepared_negative_2015_per_two_ready_roots": str(q*q/3),
        "weak_latch": {"epsilon_when_negative": str(eps),
                       "earliest_full_support_min_weight_one_previous_probe": str(weak_prob),
                       "zero_or_one_history_average_min_weight": str(weak_prob/2),
                       "minimum_iid_trials_for_tvd_095_even_with_best_readout": trials,
                       "actual_compensated_click_probability_per_raw_terminal_pair":
                           str(weak_prob*terminal_eligible)},
        "compensated_both_ancestral_clicks": {
            "fresh_independent_k_eligible_warmups_then_one_raw_final_pair": str(independent_raw),
            "one_raw_pair_recirculated_until_contact_k_plus_one_good": "0",
            "one_raw_pair_recirculated_until_contact_k_plus_one_bad": str(q**4*pn**2),
            "ratio_recycled_to_fresh_given_ready_training": str(q**4*pn**2/independent_raw),
            "number_of_new_work_cells_in_recirculation": 2*(k+1)}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    answer = calculate()
    payload = json.dumps(answer, indent=2) + "\n"
    path = HERE / "independent_results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == answer
    else:
        path.write_text(payload, encoding="utf-8")
    print(hashlib.sha256(payload.encode()).hexdigest()[:12])
