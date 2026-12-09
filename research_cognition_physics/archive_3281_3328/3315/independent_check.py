"""Recompute positive vacuum spectral weights and audit two published comparisons."""

import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def box(function, *measurements):
    """Corner extrema for the monotone functions applied below."""
    corners = itertools.product(*[(v - e, v + e) for v, e in measurements])
    values = [function(*corner) for corner in corners]
    return {"central": function(*(v for v, _ in measurements)),
            "one_quoted_error_box": [min(values), max(values)]}


def slope_prediction(data, step):
    result = box(lambda s, t: t / s, data["mass_S"], data["mass_T"])
    s, es = data["mass_S"]
    t, et = data["mass_T"]
    result["sigma_first_order_if_uncorrelated"] = (t / s) * math.hypot(es / s, et / t)
    return {
        "mass_ratio": result,
        "asymptotic_double_ratio": box(lambda s, t: math.exp(-step * (t / s - 1)),
                                       data["mass_S"], data["mass_T"])
    }


def run(d):
    meyer, chen, at = d["meyer"], d["chen"], d["athenodorou_teper"]
    probes = d["probes"]
    factors = {"S": 11 / (4 * math.pi)**2, "T": 1.0}
    compare, positive = {}, {}
    for mode, factor in factors.items():
        mass = meyer["mass_" + mode]
        amp = meyer["projected_" + mode]
        local = meyer["local_" + mode]
        low, high = probes["frequency_windows_r0"][mode]
        assert low < mass[0] - mass[1] < mass[0] + mass[1] < high
        central_raw, err_raw = chen["local_" + mode + "_raw"]
        scale = factor / chen["inv_r0_GeV"]**3
        converted = [scale * central_raw, scale * err_raw]
        compare[mode] = {
            "chen_converted": converted,
            "signed_difference_chen_minus_meyer": converted[0] - local[0],
            "pull_assuming_independent_marginals":
                (converted[0] - local[0]) / math.hypot(converted[1], local[1])
        }
        pole = box(lambda a: a * a, amp)
        local_to_projected = local[0] / math.sqrt(2 * mass[0])
        # The separately published continuum fits and rounded central values differ slightly.
        assert abs(local_to_projected - amp[0]) < 0.04
        positive[mode] = {
            "ground_atom_in_window": pole, "projected_reconstructed": local_to_projected,
            "time_floor_from_ground_atom": [
                box(lambda a, m: a*a*math.exp(-m*time), amp, mass)
                for time in probes["euclidean_times_over_r0"]]
        }
    step = probes["time_step_in_inverse_scalar_mass"]
    reference = slope_prediction(meyer, step)
    comparison = slope_prediction(at, step)
    central_1 = reference["mass_ratio"]["central"]
    central_2 = comparison["mass_ratio"]["central"]
    errors = [v["mass_ratio"]["sigma_first_order_if_uncorrelated"]
              for v in (reference, comparison)]
    result = {
        "positive_spectral_pieces": positive, "independent_operator_comparison": compare,
        "large_time_ratio_meyer": reference, "large_time_ratio_athenodorou_teper": comparison,
        "mass_ratio_difference_meyer_minus_later": central_1 - central_2,
        "mass_ratio_pull_all_uncorrelated_diagnostic": (central_1-central_2)/math.hypot(*errors),
        "tensor_cubic_irrep_ratio_same_ensembles":
            box(lambda e, t: e/t, at["mass_E"], at["mass_T2"]),
        "pole_tensor_over_scalar_at_times": [
            box(lambda fs, ft, ms, mt: (ft/fs)**2 * math.exp(-(mt-ms)*time),
                meyer["projected_S"], meyer["projected_T"], meyer["mass_S"], meyer["mass_T"])
            for time in probes["euclidean_times_over_r0"]]
    }
    assert math.isclose(reference["asymptotic_double_ratio"]["central"],
                        math.exp(-step*(central_1-1)))
    for values in positive.values():
        w, v = values["time_floor_from_ground_atom"]
        assert w["central"] > v["central"] > 0
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run(json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8")))
    path = HERE / "independent_results.json"
    serial = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        assert json.loads(path.read_text(encoding="utf-8")) == result
        print("PASS: pure SU(3) matrix elements, positive spectral weights, long-time slopes")
    else:
        path.write_text(serial, encoding="utf-8")


if __name__ == "__main__":
    main()
