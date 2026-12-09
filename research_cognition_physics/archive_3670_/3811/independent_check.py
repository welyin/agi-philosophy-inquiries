"""Two partial energy-conserving exchanges. Matrix enumeration and exact error boxes."""
import argparse
import json
import math
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def swap_work_with(shift):
    matrix = np.zeros((8, 8))
    for i in range(8):
        changed = ((i >> 2) ^ (i >> shift)) & 1
        target = i ^ ((changed << 2) | (changed << shift))
        matrix[target, i] = 1
    return matrix


def gate(prob, shift):
    return math.sqrt(1 - prob) * np.eye(8) - 1j * math.sqrt(prob) * swap_work_with(shift)


def tensor_trial(first, second, l1, l2):
    inputs = np.kron(np.kron([1, 0], [1-first, first]), [1-second, second])
    step1, step2 = gate(l1, 1), gate(l2, 0)
    intermediate = step1 @ np.diag(inputs) @ step1.conj().T
    outgoing_bit = (np.arange(8) >> 1) & 1
    monitored = intermediate * (outgoing_bit[:, None] == outgoing_bit[None, :])
    final = step2 @ intermediate @ step2.conj().T
    compared = step2 @ monitored @ step2.conj().T
    np.testing.assert_allclose(np.diag(final), np.diag(compared), atol=1e-14)
    distance = np.abs(np.linalg.eigvalsh(final - compared)).sum() / 2
    np.testing.assert_allclose(distance, first * math.sqrt(l1*(1-l1)), atol=1e-14)
    occupations = np.diag(final).real
    original, alternate = occupations[[1, 3]].sum(), occupations[4:].sum()
    expected = (1-l2)*(1-l1*first)*second + l2*l1*first*(1-second)
    np.testing.assert_allclose([original, alternate], [expected, (1-l2)*l1*first+l2*second], atol=1e-14)
    return original, alternate, distance


def signed_factors(l1, l2):
    return np.array([l2*(1+l1)-1, l2-(1-l2)*l1])


def rounded(vals):
    return [round(float(v), 12) for v in vals]


def calculate():
    audit = read("independent_inputs.json")
    cfg = read(audit["main_settings"])
    refs = read(cfg["base"])
    mechanics = read(cfg["mechanics"])
    energy = refs["Planck_Js"] * read(cfg["source"])["marker_gap_Hz"]
    unit = energy/refs["Boltzmann_J_per_K"]
    q = 1/(1+math.exp(unit/mechanics["temperature_K"]))
    cold = 1/(1+math.exp(unit/cfg["cold_preparation_K"]))
    hot = 2*q-cold
    delta = hot-cold
    a = -math.expm1(-mechanics["recovery_rate_s"]*cfg["slot_s"])
    prefactor = a*a/4
    blind = (math.sqrt(5)-1)/2
    strengths = [blind if x == "blind" else x for x in audit["gate_probabilities"]]
    for l1, l2 in product(strengths, repeat=2):
        for first, second in [(hot, cold), (q, q), (cold, hot)]:
            tensor_trial(first, second, l1, l2)
        rl = tensor_trial(hot, cold, l1, l2)
        lr = tensor_trial(cold, hot, l1, l2)
        np.testing.assert_allclose([rl[0]-lr[0], lr[1]-rl[1]], delta*signed_factors(l1,l2), atol=1e-14)
    rows = []
    for strength in strengths:
        rl = tensor_trial(hot, cold, strength, strength)
        lr = tensor_trial(cold, hot, strength, strength)
        rows.append({"lambda": round(strength,12),
                     "original_RL_minus_LR": round(prefactor*(rl[0]-lr[0]),12),
                     "work_LR_minus_RL": round(prefactor*(lr[1]-rl[1]),12),
                     "unread_energy_monitor_trace_dist_R_L": rounded([rl[2], lr[2]])})
    dgate = audit["independent_gate_halfwidth"]
    ddelta = 2*(cfg["independent_incoming_occupation_halfwidth"]+cfg["common_occupation_halfwidth"])
    error = cfg["example_false_gate_records_total_prob"]
    intervals = []
    for center in (0, delta):
        corners = [prefactor*d*signed_factors(l1,l2)
                   for l1,l2,d in product((blind-dgate, blind+dgate),
                                          (blind-dgate, blind+dgate),
                                          (center-ddelta, center+ddelta))]
        lo = np.min(corners,axis=0)-error
        hi = np.max(corners,axis=0)+error
        intervals.append([rounded((lo[i],hi[i])) for i in (0,1)])
    gaps = [intervals[1][i][0]-intervals[0][i][1] for i in (0,1)]
    assert gaps[0] < 0 < gaps[1]
    power = a*energy*(hot-q)*blind/(2*cfg["slot_s"])
    return {"tensor_factor_order": ["work", "return_first", "return_second"],
            "gate_grid_pairs_verified": len(strengths)**2,
            "two_label_case_theta_1_rows": rows,
            "error_box_by_theta_then_original_and_finalwork": intervals,
            "signed_separation_original_and_finalwork": rounded(gaps),
            "sufficient_trials_alt_midpoint_two_sided_5pct": math.ceil(8*math.log(40)/gaps[1]**2),
            "blind_gate_stationary_right_power_W": float(f"{power:.12g}"),
            "reference_and_blind_population_relax_per_tick": rounded((a, a*blind))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = calculate()
    if args.check:
        assert result == read("independent_results.json")
    else:
        with (HERE/"independent_results.json").open("x",encoding="utf-8",newline="\n") as f:
            f.write(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(result,ensure_ascii=False))
