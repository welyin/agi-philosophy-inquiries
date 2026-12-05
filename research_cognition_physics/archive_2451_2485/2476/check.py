"""Finite receiver, full charge SWAPs, and a single parity correction."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def binary_entropy(p):
    return -sum(x * math.log(x) for x in (p, 1 - p) if x > 0)


def forecasts(length, a, p):
    h = abs(1 - 2 * a)
    signed = h ** (length - 1)
    joint = [(1 - p) * a, p * (1 - a), (1 - p) * (1 - a), p * a]
    # The last two possibilities have identical total energy increment.
    free = math.log((1 - p) / p) * (a - p) - (binary_entropy(a) - binary_entropy(p))
    return {
        "selected_occupation": a,
        "net_plus_zero_minus": [joint[0], joint[2] + joint[3], joint[1]],
        "receiver_mean_gain_in_gaps": a - p,
        "all_donor_initial_excitation": length,
        "mean_sum_final_donor_excitation": length + p - a,
        "F_no_receipt": (1 + h ** length) / 2,
        "F_endpoints": (1 + signed) / 2,
        "F_net_only": (1 + signed * (1 - 2 * min(joint[2:4]))) / 2,
        "F_parity_and_paid_correction": 1.,
        "final_ergotropy_in_gaps": max(2 * a - 1, 0),
        "relative_entropy_to_initial_gibbs_nats": free,
    }


def explicit(length, a, p):
    """Track both physical occupations of every donor; the receiver is reused."""
    groups = {key: {} for key in ("none", "ends", "net", "interlaced")}
    endpoint_heat = 0.
    for initial, pt in ((0, 1 - p), (1, p)):
        columns = [{}, {}]
        for bits in itertools.product(range(2), repeat=length):
            receiver = initial
            outputs, gains = [], []
            for bit in bits:
                # Old selected donor occupation is 'bit'. Its other rail is untouched.
                outputs.append((1 - bit, receiver))
                gains.append(bit - receiver)
                receiver = bit
            coordinate = (receiver, *outputs)
            assert sum(sum(pair) for pair in outputs) + receiver == length + initial
            assert sum(gains) == receiver - initial
            parity = sum(bits) % 2
            weighted = sum((length - j) * gain for j, gain in enumerate(gains))
            assert (length * initial + weighted) % 2 == parity
            if length % 2 == 0:
                assert sum(gains[1::2]) % 2 == parity
            prob = a ** sum(bits) * (1 - a) ** (length - sum(bits))
            for branch in range(2):
                assert coordinate not in columns[branch]
                columns[branch][coordinate] = (-1) ** (parity * branch) * math.sqrt(prob)
            weight = pt * prob
            endpoint_heat += weight * sum(gains)
            keys = ("all", (initial, receiver), receiver - initial, sum(gains[1::2]) % 2)
            for group, key in zip(groups.values(), keys):
                group[key] = group.get(key, 0.) + (-1) ** parity * weight
        for col in columns:
            assert math.isclose(sum(x * x for x in col.values()), 1, abs_tol=3e-14)
        dot = sum(x * columns[1][key] for key, x in columns[0].items())
        assert math.isclose(dot, (1 - 2 * a) ** length, abs_tol=3e-14)
    scores = {key: (1 + sum(abs(x) for x in group.values())) / 2 for key, group in groups.items()}
    predicted = forecasts(length, a, p)
    for key, value in zip(scores, ["F_no_receipt","F_endpoints","F_net_only","F_parity_and_paid_correction"]):
        assert math.isclose(scores[key], predicted[value], abs_tol=3e-14)
    assert math.isclose(endpoint_heat, a - p, abs_tol=4e-14)
    return scores


def run():
    cfg = read(HERE / "inputs.json")
    original = read(HERE / cfg["route"])
    parent_inputs = HERE / cfg["route_inputs"]
    fine = read(parent_inputs.parent / read(parent_inputs)["fine_result"])["direct_fine_readout"]
    length = original["slots"]
    p = cfg["receiver_initial_excitation"]
    cases = {}
    for name, visibility in (("ten_times_and_return", original["common_rail_history_visibility"]),
                             ("full_fine_preparation", fine)):
        # Use a stable difference for the nearly coincident route columns.
        odd = -math.expm1(math.log(visibility) / length) / 2
        cases[name] = {name2: forecasts(length, a, p) for name2, a in (("difference", odd), ("sum", 1 - odd))}
        for row in cases[name].values():
            assert math.isclose(row["F_no_receipt"], (1 + visibility) / 2, abs_tol=2e-12)
            assert math.isclose(sum(row["net_plus_zero_minus"]), 1)
        assert abs(cases[name]["sum"]["receiver_mean_gain_in_gaps"] -
                   cases[name]["difference"]["receiver_mean_gain_in_gaps"] - (1 - 2 * odd)) < 1e-12
        gamma = math.asin(math.sqrt(odd))
        beta = gamma / 2
        ap, am = math.sin(gamma + beta)**2, math.sin(gamma - beta)**2
        holdout = math.sqrt(ap * am) + math.sqrt((1-ap)*(1-am))
        assert math.isclose(ap-am, math.sin(2*gamma)*math.sin(2*beta), abs_tol=1e-14)
        assert math.isclose(holdout, math.cos(2*beta), abs_tol=1e-14)
        cases[name]["blind_tilt_beta_equals_half_gamma"] = {
            "gamma_rad": gamma, "beta_rad": beta, "occupations": [ap, am],
            "net_energy_contrast_in_gaps": ap-am,
            "best_Bell_with_all_public_energy_occupations": (1 + holdout**length)/2,
        }
    short = cfg["short_control"]
    small = explicit(short["slots"],short["selected_occupation"],short["initial_excitation"])
    for a in (0., 0.13, .25, .72, .91, 1.):
        for q in (.13, .5, .88):
            explicit(cfg["explicit_swap_slots"], a, q)
    return {"round":2476, "slots":length, "same_receiver_p_initial":p,
            "material_controls":cases, "short_control_fidelities":small,
            "explicit_four_slot_swap_cases":18, "parity_meter_toggles_if_used_on_even_tick_endpoints":length}


def round_tree(value):
    if isinstance(value, dict):
        return {key: round_tree(item) for key,item in value.items()}
    if isinstance(value, list):
        return [round_tree(item) for item in value]
    if isinstance(value, float):
        return round(value, 12)
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = round_tree(run())
    payload = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode()
    out = HERE / "results.json"
    if args.check:
        if read(out) != result:
            raise SystemExit("Saved receiver, energy, or partner result differs")
    else:
        out.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest()[:12])
