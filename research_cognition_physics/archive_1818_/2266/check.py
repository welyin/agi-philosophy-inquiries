"""Reanalyse spectator-conditioned rates, using only the printed data in Table I."""

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
LEFT = ("00>10", "10>00", "01>11", "11>01")
RIGHT = ("00>01", "01>00", "10>11", "11>10")
STATES = ("00", "01", "10", "11")


def spectator_shift(rates, arrows, increment=0.0):
    # Monotone perturbation to the four printed rates, in Hz.
    return sum(s * math.log(rates[a] + s * increment)
               for a, s in zip(arrows, (1, -1, -1, 1)))


def next_path_probability(rates, path):
    probability = 1.0
    for origin, target in zip(path, path[1:]):
        total = sum(rates[f"{origin}>{dest}"] for dest in STATES if dest != origin)
        probability *= rates[f"{origin}>{target}"] / total
    return probability


def turn(data):
    cal = data["calibration"]
    example = data["example"]
    boltzmann = cal["boltzmann_J_per_K"] / cal["one_eV_J"] * 1e6
    el, interaction, er = cal["charging_energies_ueV_left_mutual_right"]
    prior = interaction / (boltzmann * cal["estimated_electronic_temperature_K"])
    names = data["rate_columns"]
    assert set(names) == {f"{a}>{b}" for a in STATES for b in STATES if a != b}
    half_round = example["printed_rate_rounding_Hz"]
    all_shifts, intervals, rows = [], [], []
    sign_pattern = (1, -1, -1, 1)
    for row in data["rows_bias_uV_rates_Hz_Teff_K_cycle1_cycle2"]:
        assert len(row) == 16 and min(row[1:13]) > half_round
        rates = dict(zip(names, row[1:13]))
        left, right = (spectator_shift(rates, side) for side in (LEFT, RIGHT))
        all_shifts.extend((left, right))
        intervals.extend((spectator_shift(rates, side, -half_round),
                          spectator_shift(rates, side, half_round)) for side in (LEFT, RIGHT))
        holdout = rates["11>10"] * rates["00>01"] / rates["01>00"] * math.exp(-left)
        lr = next_path_probability(rates, ["00", "10", "11"])
        rl = next_path_probability(rates, ["00", "01", "11"])
        around = ["00", "10", "11", "01", "00"]
        forward = next_path_probability(rates, around)
        backward = next_path_probability(rates, around[::-1])
        assert math.isclose(math.log(forward/backward), left-right, abs_tol=1e-14)
        assert math.isclose(holdout/rates["10>11"], math.exp(right-left), rel_tol=1e-14)
        rows.append({
            "bias_uV": row[0],
            "left_right_D": [left, right],
            "apparent_temperatures_K_if_LDB": [interaction / (boltzmann*d) for d in (left, right)],
            "D_if_use_whole_device_Teff": interaction / (boltzmann*row[13]),
            "heldout_10_to_11_predicted_and_printed_Hz": [holdout, rates["10>11"]],
            "predicted_next_two_trials_per_00_LR_RL_other": [lr, rl, 1-lr-rl],
            "predicted_L_first_given_both_routes": lr/(lr+rl),
            "predicted_next_four_per_00_square_fwd_rev": [forward, backward],
            "sharp_factor_if_only_this_bias_shares_T": math.exp(abs(left-right)/8)
        })
    low, high = min(all_shifts), max(all_shifts)
    optimum = (low+high)/2
    epsilon = (high-low)/8
    # Construct positive rates attaining the outer-edge bound simultaneously.
    for row in data["rows_bias_uV_rates_Hz_Teff_K_cycle1_cycle2"]:
        rates = dict(zip(names, row[1:13]))
        for side in (LEFT, RIGHT):
            delta = (optimum - spectator_shift(rates, side))/4
            assert abs(delta) <= epsilon+1e-14
            for name, sign in zip(side, sign_pattern):
                rates[name] *= math.exp(sign * delta)
            assert math.isclose(spectator_shift(rates, side), optimum, abs_tol=5e-15)
    # Effective rates have both same-bias and across-bias physical constraints
    # beyond the spectator identities; the attained bound concerns these identities alone.
    left_gate, right_gate = example["gate_offsets"]
    mu = example["lead_chemical_potentials_ueV"]
    energy = {}
    for state in STATES:
        a, b = int(state[0])-left_gate, int(state[1])-right_gate
        energy[state] = el*a*a/2 + er*b*b/2 + interaction*a*b
    d2 = energy["11"]-energy["01"]-energy["10"]+energy["00"]
    heat_lr = [mu[0]-energy["10"]+energy["00"], mu[1]-energy["11"]+energy["10"]]
    heat_rl = [mu[0]-energy["11"]+energy["01"], mu[1]-energy["01"]+energy["00"]]
    diff = [a-b for a, b in zip(heat_lr, heat_rl)]
    assert math.isclose(d2, interaction) and math.isclose(diff[0],interaction)
    assert math.isclose(sum(diff), 0, abs_tol=1e-13)
    coupling = [2*eff*e for eff, e in zip(cal["detector_efficiencies_estimated"],
                                           cal["detector_charging_energies_ueV"])]
    return {
        "round": 2266, "reference_D_for_170mK_estimate": prior, "table_I": rows,
        "joint_outer_edge_fit": {
            "midrange_dimensionless": optimum,
            "candidate_T_K_for_minimax_spectator_shifts": interaction/(boltzmann*optimum),
            "sharp_max_abs_log_rate_change": epsilon,
            "sharp_multiplicative_factor": math.exp(epsilon),
            "lower_bound_factor_allowing_print_rounding": math.exp(
                max(0, max(x[0] for x in intervals)-min(x[1] for x in intervals))/8),
            "sharp_factor_fixed_170mK": math.exp(max(abs(x-prior) for x in all_shifts)/4)
        },
        "first_law_example_ueV": {
            "conditional_energy_mixed_difference": d2,
            "junction_energy_released_L_R_for_L_first": heat_lr,
            "junction_energy_released_L_R_for_R_first": heat_rl,
            "order_contrast_L_R": diff,
            "estimated_detector_couplings_left_right": coupling,
            "two_state_envelopes_for_loading_energy_shift": [[interaction-x, interaction+x] for x in coupling]
        }
    }


def rounded(obj):
    if isinstance(obj, dict):
        return {k: rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [rounded(x) for x in obj]
    return round(obj, 10) + 0.0 if isinstance(obj, float) else obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    raw = (json.dumps(rounded(turn(source)), ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
    result = HERE / "results.json"
    if args.check:
        assert result.read_bytes() == raw
    else:
        result.write_bytes(raw)
    print("2266", hashlib.sha256(raw).hexdigest()[:12])
