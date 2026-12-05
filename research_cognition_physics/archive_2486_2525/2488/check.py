"""Check exact finite probabilities and two kinds of modular-energy calibration."""

import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def coin(bit, one_probability):
    return one_probability if bit else 1 - one_probability


def entropy(distribution):
    return -sum(p * math.log(p) for p in distribution.values() if p)


def relative(actual, target):
    return sum(p * math.log(p / target[key]) for key, p in actual.items() if p)


def marginal(distribution, slots):
    output = {}
    for word, probability in distribution.items():
        key = tuple(word[i] for i in slots)
        output[key] = output.get(key, 0) + probability
    return output


def material(weight, biased, source_t):
    probabilities = {}
    for c, a, b, s in product(range(2), repeat=4):
        if c:
            loggers = 0.5 * coin(b ^ a, biased)
        else:
            loggers = coin(a, biased) * coin(b, biased)
        # s is the source eigenstate in its c-specific eigenbasis, never a free public record.
        probabilities[c, a, b, s] = coin(c, weight) * loggers * coin(s, (1-source_t)/2)
    return probabilities


def check_recovery(actual, target, slots):
    actual_view, target_view = marginal(actual, slots), marginal(target, slots)
    errors = []
    for word, prob in actual.items():
        local = tuple(word[i] for i in slots)
        rebuilt = actual_view[local] * target[word] / target_view[local]
        errors.append(abs(prob-rebuilt))
    return max(errors)


def format_small(x):
    if isinstance(x, dict):
        return {k: format_small(v) for k, v in x.items()}
    if isinstance(x, list):
        return [format_small(v) for v in x]
    if isinstance(x, float):
        return float(f"{x:.11g}") if abs(x) > 1e-14 else 0.0
    return x


def run():
    inp = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    p, q = inp["flag_C_actual_bright_probability"], inp["flag_C_target_bright_probability"]
    e, t = inp["neutral_error_bit_one_probability"], inp["source_t"]
    actual, target = material(p, e, t), material(q, e, t)
    source_relative = relative(actual, target)
    results = {}
    for name, slots in {"CA": (0, 1), "CB": (0, 2), "C": (0,), "A": (1,), "B": (2,)}.items():
        aview, sview = marginal(actual, slots), marginal(target, slots)
        # Both references are diagonal in the same c-controlled source eigenbasis.
        # All views in this check discard S. The contrasts are exactly the operators' spectra.
        defect = []
        for word in actual:
            local = tuple(word[i] for i in slots)
            difference = math.log(target[word]/actual[word]) - math.log(sview[local]/aview[local])
            defect.append(difference)
        results[name] = {
            "relative_entropy": relative(aview, sview),
            "DPI_loss": source_relative - relative(aview, sview),
            "all_task_width": max(defect) - min(defect),
            "conditional_entropy_target_minus_actual":
                (entropy(target)-entropy(sview)) - (entropy(actual)-entropy(aview)),
            "largest_block_population_error_after_target_Petz": check_recovery(actual, target, slots)
        }
    binary_entropy = entropy({0: 1-e, 1: e})
    predicted_offset = (q-p) * (math.log(2)-binary_entropy)
    assert min(actual.values()) > 0 and min(target.values()) > 0
    for name in ("CA", "CB", "C"):
        assert abs(results[name]["DPI_loss"]) < 1e-14
        assert results[name]["all_task_width"] < 1e-14
        assert results[name]["largest_block_population_error_after_target_Petz"] < 1e-14
    for name in ("CA", "CB"):
        assert abs(results[name]["conditional_entropy_target_minus_actual"]) < 1e-14
    assert abs(results["C"]["conditional_entropy_target_minus_actual"] - predicted_offset) < 1e-14
    assert results["A"]["DPI_loss"] > 0 and results["B"]["all_task_width"] > 0
    a, b = (inp["counterexample_to_bare_local_log"][key] for key in ("a", "b"))
    radius = math.hypot(a, b)
    z = b / radius * math.tanh(radius)
    marginal_coefficient = math.atanh(z)
    assert 0 < marginal_coefficient < b
    return format_small({
        "round": 2488, "early_relative_entropy": source_relative, "views": results,
        "common_zero_point_offset": predicted_offset,
        "registered_material_holdouts": {
            "prob_private_records_agree_given_dark_bright": [(1-e)**2+e**2, 1-e],
            "private_one_probability_actual_target": [(1-p)*e+p/2, (1-q)*e+q/2],
            "source_XZ_bright": [t/9, -t*4*math.sqrt(5)/9], "source_XZ_dark": [-t, 0]
        },
        "bare_log_counterexample": {"global_local_Z_coefficient": b, "reduced_log_Z_coefficient": marginal_coefficient,
                                    "all_task_width": 2*abs(b-marginal_coefficient)}
    })


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(run(), sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    path = HERE / "results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("2488 mismatch")
    else:
        path.write_bytes(data)
    print("2488", hashlib.sha256(data).hexdigest()[:12])


if __name__ == "__main__":
    main()
