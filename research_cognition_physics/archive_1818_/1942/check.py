"""Use the four real heat endpoints to test a mutual response against one calibrated source."""
import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent


def inventory(config):
    old = runpy.run_path(str(HERE.parent/"1935"/"check.py"))
    probabilities = [config["probability_excited_A"], config["probability_excited_B"]]
    gate_a = old["gate"](old["Z"], 2, math.pi/3, 0.5)
    gate_b = old["gate"](old["Y"], 3, math.pi/4, 0.5)
    coupled = gate_b @ gate_a
    initial_transfer = old["old_transfer"]()
    # Each (initial, final) pair contributes a different real array member.
    choices = {("10", "00"): ("00", "used"), ("01", "00"): ("01", "twin"),
               ("11", "10"): ("10", "used"), ("11", "01"): ("11", "twin")}
    rates = {}
    for initial in product((0, 1), repeat=2):
        p = math.prod(prob if n else 1-prob for prob, n in zip(probabilities, initial))
        for final in product((0, 1), repeat=2):
            transition = tuple("".join(map(str, digits)) for digits in (initial, final))
            start = [old["LABELS"].index((pol, 0, *initial)) for pol in range(2)]
            stop = [old["LABELS"].index((pol, 1, *final)) for pol in range(2)]
            amp = coupled[np.ix_(stop, start)] @ initial_transfer
            rate = p*np.trace(amp.conj().T @ amp).real/2
            if transition not in choices:
                assert abs(rate) < 1e-25
                continue
            label, material = choices[transition]
            assert label == transition[0 if material=="twin" else 1] and rate > 0
            rates[label] = {"which_material": material, "initial_final": transition,
                            "probability_per_original_trial": float(rate)}
    prior = json.loads((HERE.parent/"1935"/"results.json").read_bytes())
    total = sum(row["probability_per_original_trial"] for row in rates.values())
    assert abs(total-prior["two_material_contacts_and_unknown_partner"]["0.5"]["forward"]
               ["real_probability_all_attempts"]) < 1e-10
    initial10 = rates["00"]["probability_per_original_trial"]
    initial01 = rates["01"]["probability_per_original_trial"]
    initial11 = sum(rates[key]["probability_per_original_trial"] for key in ("10", "11"))
    minimum = min(initial11, initial10, initial01, (initial10+initial01)/3)
    keep_twin = [minimum/initial10, minimum/initial01]
    assert max(keep_twin) <= 1
    allocated = {"00": initial10*(1-keep_twin[0]) + initial01*(1-keep_twin[1]),
                 "01": initial01*keep_twin[1], "10": initial10*keep_twin[0], "11": initial11}
    assert np.isclose(min(allocated.values()), minimum)
    return {"with_final_energy_tag": rates, "initial_tag_only": {
        "twin_fractions_given_initial10_or_01": keep_twin, "one_pair_per_trial": allocated,
        "optimal_minimum_per_trial": minimum,
        "both_used_and_initial_twin_may_be_kept_as_paired_observations":
            {"00": initial10+initial01, "01": initial01, "10": initial10, "11": initial11}}}


def rectangle(matrix):
    return matrix[1, 1]-matrix[0, 1]-matrix[1, 0]+matrix[0, 0]


def calculate(spec):
    heat = json.loads((HERE / spec["heat_source"]).read_bytes())
    rates = inventory(heat)
    m, q = [np.asarray(spec[key], float) for key in ("reference_couplings", "hidden_couplings")]
    origin, destination = spec["source_distance"]
    factor = spec["interaction_scale"]
    a0, b0 = spec["rest_energies"]
    outputs = {}
    for strength in spec["hidden_strengths"]:
        response = np.outer(m, m) + strength*np.outer(q, q)
        assert np.min(np.linalg.eigvalsh(response)) > -1e-12
        assert np.allclose(response[:, 0], m)
        energies = []
        for distance in (origin, destination):
            corners = np.zeros((2, 2))
            for i, j in product((0, 1), repeat=2):
                stock_a = np.array([a0, i, 0])
                stock_b = np.array([b0, 0, j])
                corners[i, j] = a0+b0+i+j-factor/distance*(stock_a@response@stock_b)
            energies.append(corners)
        first, second = energies
        work = second-first
        mixed_work = rectangle(work)
        increments = np.array([rectangle(table) for table in energies])
        gap_of_a = second[1]-second[0]
        gap_of_b = second[:, 1]-second[:, 0]
        assert np.allclose(np.diff(gap_of_a), np.diff(gap_of_b))
        assert np.isclose(mixed_work, increments[1]-increments[0])
        expected = -factor*(1/destination-1/origin)*response[1, 2]
        calibrated = -factor*(1/destination-1/origin)*response[1, 0]*response[0, 2]/response[0, 0]
        assert np.isclose(mixed_work, expected)
        outputs[str(strength)] = {
            "reference_column": response[:, 0].tolist(), "rank": int(np.linalg.matrix_rank(response)),
            "coupling_between_two_increments": response[1, 2], "work_per_corner": work.tolist(),
            "conditional_clock_gap_difference_by_distance": increments.tolist(),
            "measured_work_rectangle": mixed_work, "one_mode_prediction": calibrated}
    distance = abs(outputs["0"]["measured_work_rectangle"]-outputs["0.4"]["measured_work_rectangle"])
    assert distance > 2*4*spec["work_error_per_setting"]
    si = spec["scale_check"]
    rest_mass_increment = si["frequency_Hz"]*si["h_J_s"]/si["c_m_s"]**2
    size = si["G_m3_kg_s2"] * rest_mass_increment**2 / si["separation_m"]
    return {"heat_inventory": rates, "four_read_uncertainty": 4*spec["work_error_per_setting"],
            "two_conservative_models": outputs,
            "uncompensated_Newtonian_SI_example": {"joules": size, "equivalent_Hz": size/si["h_J_s"]}}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.10g}")
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = clean(calculate(json.loads((HERE/"inputs.json").read_bytes())))
    wire = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.check:
        assert result == json.loads((HERE/"results.json").read_bytes())
        print("1942 reciprocal energy rectangle", hashlib.sha256(wire.encode()).hexdigest()[:12])
    else:
        print(wire, end="")
