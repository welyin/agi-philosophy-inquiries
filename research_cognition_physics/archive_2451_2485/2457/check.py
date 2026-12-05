"""Compare a thermal vacuum-probability formula with gated Fock propagation."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def output_law(unitary, input_pair):
    vacuum = (0,) * len(unitary)
    amplitudes = {vacuum: 1.0}
    for column, population in enumerate(input_pair):
        for step in range(1, population + 1):
            updated = defaultdict(complex)
            for counts, amplitude in amplitudes.items():
                for row, element in enumerate(unitary[:, column]):
                    target = list(counts)
                    target[row] += 1
                    factor = math.sqrt(target[row] / step)
                    updated[tuple(target)] += element * factor * amplitude
            amplitudes = updated
    probabilities = {counts: abs(amp)**2 for counts, amp in amplitudes.items()}
    assert abs(sum(probabilities.values()) - 1) < 2e-13
    assert all(sum(counts) == sum(input_pair) for counts in probabilities)
    return probabilities


def ratio(mass, radius):
    return (radius - 2 * mass) / (radius - mass)


def compute(cfg):
    parent = json.loads((HERE / cfg["parent_inputs"]).read_bytes())
    n = np.array(cfg["mean_input"])
    q = n / (1 + n)
    a, b = cfg["bath_efficiency"], cfg["mass_delivery_efficiency"]
    limit = cfg["largest_delivered_input"]
    mass, energy, radius = (cfg[key] for key in (
        "initial_mass", "energy_per_delivery", "inner_clock_radius"))
    assert cfg["outer_clock_radius"] == 2 * radius
    clock = [ratio(mass + j * energy, radius) for j in range(limit + 1)]
    assert all(abs(radius * (1 - z) / (2 - z) - (mass + j * energy)) < 1e-14
               for j, z in enumerate(clock))
    edge = (clock[0] + clock[1]) / 2
    assert [z < edge for z in clock] == [False] + [True] * limit
    tail = 1 - sum(np.prod(1 - q) * q[0]**i * q[1]**(total-i)
                   for total in range(limit+1) for i in range(total+1))
    outcomes = []
    for phase in parent["phase_over_pi"]:
        d = np.exp(1j * math.pi * phase)
        u = np.array([[1,1,1,1], [1,d,-1,-d], [1,-1,1,-1], [1,-d,-1,d]]) / 2
        assert np.allclose(u.conj().T @ u, np.eye(4))
        coherence = u[:2, :2] @ np.diag(n) @ u[:2, :2].conj().T
        mean = n.sum() / 4
        determinant = (1 + a * mean) * (1 + b * mean) - a*b*abs(coherence[0,1])**2
        both = 1 - 1/(1+a*mean) - 1/(1+b*mean) + 1/determinant
        gated = 0.
        for total in range(limit + 1):
            for i in range(total + 1):
                weight = np.prod(1 - q) * q[0]**i * q[1]**(total-i)
                law = output_law(u, (i, total-i))
                gated += weight * sum(prob*(1-(1-a)**counts[0])*(1-(1-b)**counts[1])
                                      for counts, prob in law.items())
        assert -1e-13 <= both - gated <= tail + 1e-13
        tag = output_law(u, (1, 1))
        tagged_both = a*b*tag[(1,1,0,0)]
        overlap = (1 + math.cos(math.pi * phase)) / 8
        assert abs(tagged_both - a*b*overlap) < 1e-14
        outcomes.append({"phase_over_pi":phase, "unlimited_joint_probability":round(both,12),
                         "gated_all_launch_joint_probability":round(gated,12),
                         "tagged_conditional_both":round(tagged_both,12),
                         "tagged_contribution_per_launch":round(np.prod((1-q)*q)*tagged_both,12)})
    gap = outcomes[0]["gated_all_launch_joint_probability"] - outcomes[1]["gated_all_launch_joint_probability"]
    err = cfg["joint_readout_tv_budget"]
    assert gap > 2 * err
    # Two-sided Hoeffding for a single prechosen phase tested against the midpoint.
    trials = math.ceil(math.log(200) / (2*(gap/2-err)**2))
    return {"round":2457, "outcomes":outcomes, "max_overflow_probability":round(tail,12),
            "unlimited_single_bath_click":round(a*mean/(1+a*mean),12),
            "unlimited_single_mass_click":round(b*mean/(1+b*mean),12),
            "gated_joint_probability_gap":round(gap,12),
            "ratio_baseline":round(clock[0],12), "ratio_threshold":round(edge,12),
            "minimum_mass_bin_half_spacing":round(min(np.subtract(clock[:-1],clock[1:]))/2,12),
            "one_unit_area_relative_increase":round((1+energy/mass)**2-1,12),
            "one_percent_single_phase_trial_budget":trials}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    replay = ap.parse_args().check
    result = compute(json.loads((HERE / "inputs.json").read_bytes()))
    path = HERE / "results.json"
    if replay or path.exists():
        assert result == json.loads(path.read_bytes())
    else:
        path.write_text(json.dumps(result,indent=2) + "\n", encoding="utf-8")
    print("2457 primary", hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
