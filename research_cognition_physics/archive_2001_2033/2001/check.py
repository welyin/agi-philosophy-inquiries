"""Retrospective calorimetry and prospective correction on one physical birth tree."""

import argparse
from collections import defaultdict
from fractions import Fraction as F
import hashlib
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
PHI = I.reshape(-1)/np.sqrt(2)


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-12)


def bell_table(config):
    origin = runpy.run_path(str(HERE/config["birth_program"]))
    _, raw = origin["original"]()
    n = config["birth_count"]
    table = {}
    for bits in product((0, 1), repeat=n):
        branch = I
        for bit in bits:
            branch = raw[bit] @ branch
        close(branch.conj().T @ branch, I/2**n)
        h = sum(bits) % 2
        for g, extra in product((0, 1), ("I", "Y", "Z")):
            extra_gate = {"I": I, "Y": Y, "Z": Z}[extra]
            final = extra_gate @ (Y if g else I) @ branch * np.sqrt(2**n)
            fidelity = abs(np.vdot(PHI, np.kron(final, I) @ PHI))**2
            close(fidelity, round(fidelity))
            passed = round(fidelity)
            if extra == "I":
                assert passed == (h == g)
            elif extra == "Z":
                assert passed == 0
            table[bits, g, extra] = passed
    return table


def meter_table(config):
    meter = runpy.run_path(str(HERE/config["meter_program"]))
    spec = json.loads((HERE/config["meter_spec"]).read_bytes())
    frozen = json.loads((HERE/config["meter_reference_result"]).read_bytes())
    bath = list(map(F, frozen["bath_Gibbs_populations"]))
    assert bath == [F(9,16), F(3,16), F(3,16), F(1,16)]
    levels, ready = spec["weight_levels"], spec["weight_ready_level"]
    spectrum = meter["H"]
    gate = meter["energy_gate"](levels)
    table = {}
    for h, g in product((0,1), repeat=2):
        code = (h-g) % 3
        outcomes = []
        for old, probability in enumerate(bath):
            shape = (4, 4, levels)
            column = gate[:,np.ravel_multi_index((code,old,ready), shape)]
            pointer, new, weight = np.unravel_index(column.argmax(), shape)
            close(column.max(), 1)
            heat = int(spectrum[new] - spectrum[old])
            assert pointer == old and heat == ready-weight
            assert heat == (h^g) - spectrum[old]
            outcomes.append((heat, probability))
        table[h, g] = outcomes
    return table


def experiment(config, bells, meter, mechanism, mode="sealed"):
    n = config["birth_count"]
    joint = defaultdict(F)
    for bits in product((0,1), repeat=n):
        h = sum(bits) % 2
        for wt, we, wc in product(range(4), repeat=3):
            t, e, c = int(wt == 3), int(we == 3), int(wc == 3)
            mistake = t if mechanism == "tagged_error" else e
            r = h ^ mistake
            decision = r ^ t if mode == "trained" and mechanism == "tagged_error" else r
            extra = "I"
            if mode == "rerouted" and (mistake ^ c):
                extra = "Y"
            elif mode == "phase":
                extra = "Z"
            passed = bells[bits, decision, extra]
            for heat, p in meter[h, decision]:
                joint[r, t, passed, heat] += p/F(2**n * 64)
    assert sum(joint.values()) == 1
    return joint


def summary(joint):
    grouped = {}
    for r, t in product((0,1), repeat=2):
        rows = [(b,q,p) for (rr,tt,b,q),p in joint.items() if (rr,tt)==(r,t)]
        weight = sum(p for b,q,p in rows)
        mean = sum(q*p for b,q,p in rows)/weight
        bell = sum(b*p for b,q,p in rows)/weight
        grouped[f"{r},{t}"] = {"weight": str(weight), "heat_in_gaps": str(mean),
                               "Bell_pass": str(bell)}
    def expect(function):
        return sum(function(b,q)*p for (_,_,b,q),p in joint.items())
    mean, fidelity = expect(lambda b,q:q), expect(lambda b,q:b)
    hot_pass = expect(lambda b,q:int(b and q == 1))
    cold_fail = expect(lambda b,q:int(not b and q == -2))
    false_pass, false_failure = F(16,9)*hot_pass, 16*cold_fail
    assert fidelity == F(1,2)-mean+false_pass-false_failure
    return {"Bell_pass": str(fidelity), "mean_bath_gain_in_gaps": str(mean),
            "heat_probabilities_in_bins_minus2_minus1_zero_plus1":
                [str(expect(lambda b,q: int(q==k))) for k in range(-2,2)],
            "Bell_pass_and_heat_plus_one": str(hot_pass),
            "Bell_fail_and_heat_minus_two": str(cold_fail),
            "actual_quantum_result_disagrees_with_comparison_pages": str(false_pass+false_failure),
            "pass_heat_covariance_in_gaps": str(expect(lambda b,q:b*q)-fidelity*mean),
            "by_notices_r_t": grouped}


def calculate():
    config = json.loads((HERE/"inputs.json").read_bytes())
    bells, meter = bell_table(config), meter_table(config)
    cases = {}
    for mechanism in config["branch_routings"]:
        sealed = summary(experiment(config,bells,meter,mechanism))
        trained = summary(experiment(config,bells,meter,mechanism,"trained"))
        rows = sealed["by_notices_r_t"].values()
        prediction = F(1,2) + sum(F(v["weight"])*abs(F(v["heat_in_gaps"])) for v in rows)
        assert prediction == F(trained["Bell_pass"])
        assert F(sealed["Bell_pass"]) == F(3,4)
        assert F(sealed["pass_heat_covariance_in_gaps"]) == -F(3,16)
        assert F(sealed["Bell_pass_and_heat_plus_one"]) == 0
        cases[mechanism] = {"sealed_decision": sealed, "future_decision": trained,
                            "heat_trained_fidelity_gain": str(prediction-F(sealed["Bell_pass"]))}
    common = cases["independent_error"]["sealed_decision"]
    other = cases["tagged_error"]["sealed_decision"]
    assert all(x==other[k] for k,x in common.items() if k!="by_notices_r_t")
    rival = summary(experiment(config,bells,meter,"independent_error","rerouted"))
    assert rival["Bell_pass_and_heat_plus_one"] == "27/256"
    assert rival["pass_heat_covariance_in_gaps"] == "0"
    assert rival["by_notices_r_t"] == common["by_notices_r_t"]
    assert rival["heat_probabilities_in_bins_minus2_minus1_zero_plus1"] == common["heat_probabilities_in_bins_minus2_minus1_zero_plus1"]
    phase = summary(experiment(config,bells,meter,"independent_error","phase"))
    assert phase["Bell_pass"] == "0" and phase["heat_probabilities_in_bins_minus2_minus1_zero_plus1"] == common["heat_probabilities_in_bins_minus2_minus1_zero_plus1"]
    old = json.loads((HERE/config["earlier_routing_calibration"]).read_bytes())
    four = old["four_different_independent_notices"]
    cold = F(1,2)-F(four["Bell_fidelity"])
    probability = F(27,256)
    n = config["no_observed_forbidden_events_example_N"]
    return {"models": cases, "same_marginals_with_independent_quantum_error": rival,
            "undetected_Z_Bell_pass": phase["Bell_pass"],
            "old_four_link_predicted_mean_bath_gain_in_gaps": str(cold),
            "iid_no_forbidden_in_N_probability_for_rival": round(float((1-probability)**n),11),
            "iid_zero_hits_one_sided_upper_probability": round(1-float(F(config["one_sided_tail"]))**(1/n),11),
            "observation": None}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    results = calculate()
    out = HERE/"results.json"
    if args.check:
        if json.loads(out.read_bytes()) != results:
            raise SystemExit("2001 results differ")
    else:
        out.write_bytes((json.dumps(results,indent=2)+"\n").encode())
    print("2001 verified", hashlib.sha256(out.read_bytes()).hexdigest()[:12])
