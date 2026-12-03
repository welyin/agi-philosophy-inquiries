"""Finite two-cut reference replacement. Python standard library only."""

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
IDENTITY = ((1.0, 0.0), (0.0, 1.0))
X = ((0.0, 1.0), (1.0, 0.0))
Z = ((1.0, 0.0), (0.0, -1.0))


def linear(a, first, b, second):
    return tuple(tuple(a * first[i][j] + b * second[i][j] for j in range(2))
                 for i in range(2))


def times(first, second):
    return tuple(tuple(sum(first[i][k] * second[k][j] for k in range(2))
                       for j in range(2)) for i in range(2))


def trace(first):
    return first[0][0] + first[1][1]


def spectrum(first):
    mid = trace(first) / 2
    rad = math.hypot((first[0][0] - first[1][1]) / 2, first[0][1])
    return mid - rad, mid + rad


def apply_function(first, function):
    low, high = spectrum(first)
    if high == low:
        return linear(function(low), IDENTITY, 0.0, first)
    slope = (function(high) - function(low)) / (high - low)
    return linear(slope, first, function(low) - slope * low, IDENTITY)


def relative(first, second):
    log_ratio = linear(1, apply_function(first, math.log),
                       -1, apply_function(second, math.log))
    return trace(times(first, log_ratio))


def entropy(first):
    return -sum(x * math.log(x) for x in spectrum(first))


def src(t):
    return linear(0.5, IDENTITY, -t / 2, X)


def bright(t, gate):
    return times(times(gate, src(t)), gate)


def expected(first, obs):
    return trace(times(first, obs))


def ber_div(first, second):
    return first * math.log(first / second) + (1 - first) * math.log((1 - first) / (1 - second))


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if isinstance(value, float):
        return float(f"{value:.11g}") if abs(value) > 1e-14 else 0.0
    return value


def run():
    inp = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    t = inp["source_t"]
    u = inp["incorrect_bright_source_t"]
    p, q = inp["actual_bright_fraction"], inp["target_bright_fraction"]
    gate = linear(2 / 3, X, math.sqrt(5) / 3, Z)
    s0, s1, s2 = src(t), bright(t, gate), bright(u, gate)
    weights = (1-p, p)
    targets = (1-q, q)
    mutual = entropy(linear(1-p, s0, p, s1)) - ((1-p) * entropy(s0) + p * entropy(s1))
    comm = linear(1, times(s0, s1), -1, times(s1, s0))
    trace_norm_comm = 2 * abs(comm[0][1])
    loss = 0.0
    max_exact_defect = 0.0
    max_petz_error = 0.0
    round_div = 0.0
    for f, g, cond in zip(weights, targets, (s0, s1)):
        actual = linear(f, cond, 0, IDENTITY)
        target = linear(g, cond, 0, IDENTITY)
        round_div += relative(actual, target)
        logs = linear(-1, apply_function(actual, math.log), 1, apply_function(target, math.log))
        defect = linear(1, logs, -math.log(g/f), IDENTITY)
        max_exact_defect = max(max_exact_defect, *(abs(x) for x in spectrum(defect)))
        root = apply_function(target, math.sqrt)
        petz = linear(f / g, times(root, root), 0, IDENTITY)
        max_petz_error = max(max_petz_error, *(abs(x) for x in spectrum(linear(1, petz, -1, actual))))
        loss += relative(actual, target) - f * math.log(f/g)
    assert max_exact_defect < 2e-14 and max_petz_error < 2e-14 and abs(loss) < 2e-14
    assert abs(trace_norm_comm - t*t*4*math.sqrt(5)/9) < 1e-14 and mutual > 0
    opportunities = inp["opportunities"]
    rare = -math.expm1(math.log(inp["history_visibility"]) / opportunities) / 2
    twice = inp["rare_rate_ratio_target_to_actual"] * rare
    raw = linear(1, apply_function(s1, math.log), -1, apply_function(s2, math.log))
    endpoints = spectrum(raw)
    width = max(0, *endpoints) - min(0, *endpoints)
    forward = rare * relative(s2, s1)
    backward = twice * relative(s1, s2)
    physical_axis = times(times(gate, X), gate)
    probes = [linear(.5, IDENTITY, sign/2, physical_axis) for sign in (-1, 1)]
    targeted = expected(probes[1], raw) - expected(probes[0], raw)
    assert abs(forward - rare * ber_div((1+u)/2, (1+t)/2)) < 1e-14
    assert abs(backward - twice * ber_div((1+t)/2, (1+u)/2)) < 1e-14
    assert abs(width - math.log(17/12)) < 1e-14 and abs(targeted-width) < 1e-14
    matched_zero_shift = (q-p) * (entropy(s1) - entropy(s0))
    alternate_zero_shift = (q-p) * (entropy(s1) - entropy(src(0)))
    assert abs(matched_zero_shift) < 1e-14
    assert abs(alternate_zero_shift - (q-p) * (-.8*math.log(.8)-.2*math.log(.2)-math.log(2))) < 1e-14
    return clean({
        "round": 2486,
        "matched": {
            "actual_flag_beta_gap": math.log((1-p)/p), "target_flag_beta_gap": math.log((1-q)/q),
            "source_XZ_dark": [expected(s0, X), expected(s0, Z)], "source_XZ_bright": [expected(s1, X), expected(s1, Z)],
            "conditional_commutator_trace_norm": trace_norm_comm, "mutual_information_actual": mutual,
            "early_D_actual_target": round_div, "late_D_actual_target": ber_div(p, q),
            "maximum_operator_error": max_exact_defect, "maximum_recovered_block_error": max_petz_error,
            "bright_source_splitting_of_modular_readings": math.log((1+t)/(1-t)),
            "own_reference_zero_shift": matched_zero_shift,
            "own_zero_shift_if_dark_source_is_maximally_mixed_in_both_batches": alternate_zero_shift
        },
        "wrong_bright_source_temperature": {
            "actual_rare_weight": rare, "target_rare_weight": twice, "forward_DPI_loss": forward,
            "reverse_DPI_loss": backward, "bright_defect_eigenvalues": endpoints, "all_task_width": width,
            "two_targeted_probe_difference": targeted, "fixed_rate_all_start_width": rare*width,
            "target_bright_modular_splitting": math.log((1+t)/(1-t)),
            "actual_bright_modular_splitting": math.log((1+u)/(1-u))
        }
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = (json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path = HERE / "results.json"
    if args.check:
        if path.read_bytes() != out:
            raise SystemExit("2486 mismatch")
    else:
        path.write_bytes(out)
    print("2486", hashlib.sha256(out).hexdigest()[:12])


if __name__ == "__main__":
    main()
