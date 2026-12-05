"""Compare the original ordered receiver and a spin-preserving charged-current program."""
import argparse
import itertools
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def gram_blocks(eta):
    # The spin basis is ordered by physical rails. The coded spin is on rail 3.
    eye = np.eye(2)
    singlet = np.array([0, 1, -1, 0]) / math.sqrt(2)
    embedding = np.kron(singlet[:, None], eye)
    swap23 = np.eye(8).reshape(2,2,2,8).swapaxes(1,2).reshape(8,8)
    up = np.diag([1.0, 0.0])
    action = np.kron(np.eye(4), up) * math.sin(2 * eta)
    bare = embedding.T @ action @ embedding
    shield = embedding.T @ swap23 @ action @ swap23 @ embedding
    assert np.allclose(bare, math.sin(2 * eta) * up, rtol=1e-14, atol=0)
    assert np.allclose(shield, 0.5 * math.sin(2 * eta) * eye, rtol=1e-14, atol=0)
    def bell_fidelity(block):
        norm = np.trace(block.T @ block)
        return float(np.trace(block)**2 / (2 * norm))
    return float(shield[0,0]**2), bell_fidelity(bare), bell_fidelity(shield)

def calculate():
    cfg = read(HERE / "inputs.json")
    trap = read(HERE / cfg["trap"])
    neutral = tuple(trap["flavor_codes"]["udd"])
    charged = tuple(trap["flavor_codes"]["uud"])
    def raise_one(word, index):
        return word[:index] + (2,) + word[index+1:]
    direct = [raise_one(neutral, i) for i, q in enumerate(neutral) if q == -1]
    routed = (neutral[1], neutral[0], neutral[2])
    assert charged not in direct and raise_one(routed, 2) == charged
    assert sum(charged) - sum(neutral) == 3
    # Enumerate the normalized antisymmetric three-colour tensor.
    epsilon = np.zeros((3,3,3))
    for order in itertools.permutations(range(3)):
        inversions = sum(i > j for p,i in enumerate(order) for j in order[p+1:])
        epsilon[order] = (-1)**inversions / math.sqrt(6)
    assert np.isclose(np.sum(epsilon**2), 1)
    assert np.allclose(epsilon.swapaxes(0,1), -epsilon)
    v = read(HERE / cfg["weak_scale"])["vev_from_same_weak_scale_GeV"]
    vud = read(HERE / cfg["charged_vertex"])["Vud"]
    eta = vud * cfg["integrated_packet_overlap_GeV2"] / (2 * v**2)
    strength, bare_f, shield_f = gram_blocks(eta)
    assert math.isclose(strength, math.sin(2 * eta)**2 / 4)
    assert math.isclose(bare_f, 0.5) and math.isclose(shield_f, 1.0)
    previous = read(HERE / cfg["fit"])["runs"]
    err = cfg["relative_accepted_operator_error"]
    dp = cfg["flavor_probability_error"]
    rates = {}
    for flight in ["1", "17"]:
        pe = previous[flight]["fitted_points"]["delta_minus70"]["reverse"]
        rates[flight] = {"L_km":previous[flight]["common_baseline_km"], "P_mu_to_e":pe,
                         "flag_per_matched_input":pe*strength,
                         "interval":[(pe-dp)*strength*(1-err)**2, (pe+dp)*strength*(1+err)**2]}
    ratio = rates["17"]["flag_per_matched_input"]/rates["1"]["flag_per_matched_input"]
    low, high = rates["1"]["interval"]
    low17, high17 = rates["17"]["interval"]
    # Use the sum of positive old finite-window error allowances as a conservative
    # allowance for either individual direction, provided the new ports qualify.
    previous_allowance = max(previous[f]["windows"]["8000"]["material_difference_error"] for f in rates)
    short_pe, long_pe = (rates[f]["P_mu_to_e"] for f in ("1","17"))
    old_budget_ratio = [(long_pe-previous_allowance)/(short_pe+previous_allowance)*((1-err)/(1+err))**2,
                        (long_pe+previous_allowance)/(short_pe-previous_allowance)*((1+err)/(1-err))**2]
    false_flag = cfg["comparison_background_per_input"]
    contaminated = (rates["17"]["flag_per_matched_input"] + false_flag) / (rates["1"]["flag_per_matched_input"] + false_flag)
    return {"previous_8km_allowance":previous_allowance, "ratio_if_previous_allowance_applies":old_budget_ratio,
            "ratio_with_uncorrected_common_background":contaminated, "direct_one_current_words":direct, "routed_word":routed, "em_units_with_emitted_electron":sum(charged)-3,
            "pulse_area":eta, "per_incident_e_flavor":strength, "direct_routed_bell_fidelity":bare_f,
            "protected_bell_fidelity":shield_f, "two_spin_pulses_seconds":2*math.pi*trap["hbar_GeV_s"]/trap["Jspin"],
            "normalized_event_rates":rates, "holdout_ratio":ratio, "ratio_interval":[low17/high,high17/low],
            "conditional_purification_distance_upper":2*err/(1-err)}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    value = json.loads(json.dumps(calculate(), allow_nan=False))
    file = HERE / "results.json"
    if args.check:
        def matches(actual, saved):
            if isinstance(actual,dict):
                return actual.keys()==saved.keys() and all(matches(x,saved[k]) for k,x in actual.items())
            if isinstance(actual,list):
                return len(actual)==len(saved) and all(matches(x,y) for x,y in zip(actual,saved))
            return math.isclose(actual,saved,rel_tol=2e-13,abs_tol=1e-42)
        assert matches(value,read(file))
    else:
        file.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(value["holdout_ratio"],value["ratio_interval"])
