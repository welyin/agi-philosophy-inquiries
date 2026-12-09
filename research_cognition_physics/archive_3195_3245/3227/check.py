"""Frequency shifts from independent single-excitation calibration. No data downloads."""
import argparse
from itertools import product
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def partitions(total, length):
    if length == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for others in partitions(total - first, length - 1):
            yield (first,) + others


def sector(total, fq, fm, couplings, anharm):
    basis = list(partitions(total, len(fm) + 1))
    row = {state: i for i, state in enumerate(basis)}
    h = np.zeros((len(basis), len(basis)))
    for i, state in enumerate(basis):
        q = state[0]
        h[i, i] = q * fq - 0.5 * anharm * q * (q - 1) + np.dot(fm, state[1:])
        for j, g in enumerate(couplings):
            n = state[j + 1]
            if n:
                target = list(state)
                target[0] += 1
                target[j + 1] -= 1
                t = row[tuple(target)]
                h[i, t] = h[t, i] = g * math.sqrt((q + 1) * n)
    energy, vectors = np.linalg.eigh(h)
    return {state: (energy[np.argmax(vectors[i]**2)], np.max(vectors[i]**2))
            for i, state in enumerate(basis)}


def readings(fq, fm, gs, anharm):
    one = sector(1, fq, fm, gs, anharm)
    two = sector(2, fq, fm, gs, anharm)
    q = (1,) + (0,) * len(fm)
    shifts, weights = [], []
    for m in range(len(fm)):
        n = tuple(int(i == m) for i in range(len(fm)))
        e01, w01 = one[(0,) + n]
        e11, w11 = two[(1,) + n]
        shifts.append(e11 - one[q][0] - e01)
        weights.append(min(w01, w11, one[q][1]))
    return float(one[q][0]), np.array(shifts), weights


def bisect(fun, bounds):
    lo, hi = bounds
    negative = fun(lo) < 0
    assert negative != (fun(hi) < 0)
    for _ in range(45):
        mid = (lo + hi) / 2
        if (fun(mid) < 0) == negative:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def rounded(x):
    return round(float(x), 7)


def occupation_spacings(fq, fm, gs, anharm):
    """Adjacent clock intervals with 0..3 quanta in one mode, its partner empty."""
    blocks = [sector(n, fq, fm, gs, anharm) for n in range(5)]
    rows = []
    for mode in range(len(fm)):
        clock, weights = [], []
        for n in range(4):
            phonons = tuple(n if i == mode else 0 for i in range(len(fm)))
            g, wg = blocks[n][(0,) + phonons]
            e, we = blocks[n + 1][(1,) + phonons]
            clock.append(e - g)
            weights.extend([wg, we])
        rows.append({"from_n_0_1_2": list(map(rounded, np.diff(clock))),
                     "minimum_branch_overlap": rounded(min(weights))})
    return rows


def test_anchor(fq, mode, fm, gs, anharm):
    d = fq - fm[mode]
    _, both, weights = readings(fq, fm, gs, anharm)
    bare = bisect(lambda x: readings(x, fm, gs, anharm)[0] - fq, (fq - 8, fq + 8))
    _, exact_dressed, other_weights = readings(bare, fm, gs, anharm)
    _, single, _ = readings(fq, [fm[mode]], [gs[mode]], anharm)
    return {"second_order": rounded(-2 * gs[mode]**2 * anharm / (d * (d - anharm))),
            "one_mode_exact": rounded(single[0]),
            "all_listed_modes_exact_bias_as_bare": rounded(both[mode]),
            "all_listed_modes_exact_bias_as_vacuum_transition": rounded(exact_dressed[mode]),
            "minimum_target_bare_overlap": rounded(min(weights[mode], other_weights[mode]))}


def joint_result(parameters):
    fm, gs = parameters["modes"], parameters["couplings"]
    width = parameters["coupling_width"]
    anharm = parameters["anharmonicity_positive"]
    joint = parameters["joint_ramsey"]
    s1, s2 = joint["shifts"]
    w1, w2 = joint["widths"]

    def calibrate_upper(couplings, target):
        fq = bisect(lambda x: readings(x, fm, couplings, anharm)[1][1] - target,
                    joint["trial_bare_bias_bracket"])
        _, shifts, weights = readings(fq, fm, couplings, anharm)
        return fq, float(shifts[0]), min(weights)

    fq, lower, overlap = calibrate_upper(gs, s2)
    # Eight deterministic endpoint checks only. They need no covariance assumption.
    sensitivity = [calibrate_upper((gs[0] + a * width, gs[1] + b * width), s2 + c * w2)[1]
                   for a, b, c in product((-1, 1), repeat=3)]
    ratio = fm[0] / fm[1]
    return {"bare_bias_inferred_from_upper": rounded(fq),
            "lower_shift_held_out_model": rounded(lower),
            "lower_measured_minus_model": rounded(s1 - lower),
            "min_overlap_central": rounded(overlap),
            "occupation_resolved_at_upper_calibrated_bias": occupation_spacings(fq, fm, gs, anharm),
            "range_at_8_coupling_and_anchor_error_corners": list(map(rounded, (min(sensitivity), max(sensitivity)))),
            "same_energy_gain_lower_prediction": rounded(s2 * ratio),
            "same_energy_gain_residual": rounded(s1 - ratio * s2),
            "maximum_sum_of_quoted_marginal_widths_for_residual": rounded(w1 + ratio * w2),
            "per_energy_gain_ratio_lower_to_upper": rounded(s1 / (ratio * s2)),
            "equal_superposition_ideal_first_contrast_zero_us": rounded(1 / (2 * abs(s1 - s2)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    double = data["double_cavity"]
    results = {}
    for item in double["fixed_operating_points"]:
        results[item["experiment"]] = test_anchor(item["qubit"], item["mode"], double["modes"],
                                                  double["couplings"], double["anharmonicity_positive"])
        results[item["experiment"]]["upper_occupation_resolved_at_nominal_bias"] = occupation_spacings(
            item["qubit"], double["modes"], double["couplings"], double["anharmonicity_positive"])[1]
    results["joint_measurement"] = joint_result(double)
    five = data["five_cavity"]
    results["2019 different chip"] = test_anchor(five["qubit"], five["mode"], five["modes"],
                                                 five["couplings"], five["anharmonicity_positive"])
    assert abs(results["joint_measurement"]["same_energy_gain_residual"]) > 0.3
    assert results["joint_measurement"]["min_overlap_central"] > 0.85
    path = HERE / "results.json"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == results
        print("3227 verified")
    else:
        path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
