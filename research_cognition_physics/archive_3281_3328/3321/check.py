"""Reanalyse ALPHA's tabulated continuum and finite-spacing measurements."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def propagate(function, data, width):
    """Evaluate every corner of a Cartesian sensitivity box (not a confidence level)."""
    central = function(*(v for v, _ in data))
    limits = [(v - width * s, v + width * s) for v, s in data]
    corners = [function(*point) for point in itertools.product(*limits)]
    return {"central": central, "box": [min(corners), max(corners)]}


def ratios_and_arms(config):
    a, b = config["calibration_window"]
    mass = float(b) / float(a)
    length = config["length0_over_length0_chiral"]
    rc, rw = (config["continuum_ratios"][key] for key in
              ("sqrt_tc_over_sqrt_t0", "sqrt_t0_over_w0"))
    width = config["component_error_half_width_in_reported_sigmas"]
    pair = lambda series: [series[a], series[b]]
    base = pair(length)
    low_c = pair(rc)
    low_w = pair(rw)
    forward = lambda x, y: y / x
    inverse = lambda x, y: x / y
    zero = propagate(inverse, base, width)
    shape_c = propagate(inverse, low_c, width)
    shape_w = propagate(forward, low_w, width)
    shape_split = propagate(lambda ca, cb, wa, wb: math.log(cb * wb / (ca * wa)),
                            low_c + low_w, width)
    fixed = {
        "S0": zero,
        "Sc": propagate(lambda la, lb, ca, cb: la / lb * ca / cb, base + low_c, width),
        "Sw": propagate(lambda la, lb, wa, wb: la / lb * wb / wa, base + low_w, width),
    }
    slopes = {name: {"central": math.log(v["central"]) / math.log(mass),
                     "box": [math.log(x) / math.log(mass) for x in v["box"]]}
              for name, v in fixed.items()}
    arms = {
        "fixed_Lambda2": {"M": mass, "Lambda2": 1, **{k: v["central"] for k, v in fixed.items()}},
        "retuned_fixed_S0_same_z_endpoints": {"M": mass / zero["central"], "Lambda2": 1 / zero["central"],
            "S0": 1, "Sc": shape_c["central"], "Sw": shape_w["central"]},
        "common_scaling_same_M_as_fixed_Lambda2_arm": {name: mass for name in ("M", "Lambda2", "S0", "Sc", "Sw")}
    }
    for name, values in list(arms.items())[:2]:
        assert math.isclose(values["M"] / values["Lambda2"], mass)
        assert math.isclose(math.log(values["Sw"] / values["Sc"]), shape_split["central"])
    assert shape_c["box"][1] < 1 < shape_w["box"][0]
    assert 0 < slopes["S0"]["box"][0] < slopes["S0"]["box"][1] < 1
    return {"z_ratio": mass, "fixed_Lambda2_scale_ratios": fixed, "secant_slopes": slopes,
            "Sc_over_S0_change": shape_c, "Sw_over_S0_change": shape_w,
            "log_Sw_over_Sc_change": shape_split,
            "optimal_common_log_mismatch": {"central": shape_split["central"] / 2,
                                            "box": [x / 2 for x in shape_split["box"]]},
            "finite_protocols_scale_ratios": arms}


def ratio_holdouts(config):
    a, b = config["calibration_window"]
    results = {}
    for name, table in config["continuum_ratios"].items():
        predictions = {}
        for power in (2, 1):
            inv = lambda z: float(z) ** (-power)
            xa, xb = inv(a), inv(b)
            targets = {}
            for target in config["gradient_ratio_holdouts"]:
                weight_a = (inv(target) - xb) / (xa - xb)
                weight_b = 1 - weight_a
                va, sa = table[a]
                vb, sb = table[b]
                measured, sm = table[target]
                prediction = weight_a * va + weight_b * vb
                # Different masses use independent ensembles and individual continuum fits.
                error = math.hypot(weight_a * sa, weight_b * sb)
                targets[target] = {"prediction": prediction, "prediction_stat_error": error,
                                   "measured": measured, "stat_error": sm,
                                   "measurement_minus_prediction": measured - prediction,
                                   "pull_marginal": (measured - prediction) / math.hypot(error, sm)}
            predictions["inverse_power_" + str(power)] = targets
        results[name] = predictions
    return results


def force_holdouts(config):
    anchor = config["force_anchor"]
    ensemble = config["force_ensemble"]
    force = ensemble["r0_over_a"]
    flow = ensemble["t0_over_a_squared"]
    width = config["component_error_half_width_in_reported_sigmas"]
    output = {}
    for target in config["force_holdouts"]:
        inputs = [force[anchor], flow[anchor], flow[target]]
        predict = lambda r, ta, tb: r * math.sqrt(tb / ta)
        result = propagate(predict, inputs, width)
        mismatch = propagate(lambda r, ta, tb, measured: measured / predict(r, ta, tb) - 1,
                             inputs + [force[target]], width)
        output[target] = {"predicted_r0_over_a": result, "measured_r0_over_a": force[target],
                          "relative_residual": mismatch}
    return output


def evaluate(config):
    return {"flow_window": ratios_and_arms(config), "out_of_fit": ratio_holdouts(config),
            "finite_lattice_static_force": force_holdouts(config)}


def check(reference, actual):
    if isinstance(actual, dict):
        assert actual.keys() == reference.keys()
        for name, value in actual.items():
            check(reference[name], value)
    elif isinstance(actual, list):
        assert len(actual) == len(reference)
        for old, new in zip(reference, actual):
            check(old, new)
    else:
        assert math.isclose(actual, reference, rel_tol=1e-11, abs_tol=1e-13), (reference, actual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = evaluate(json.loads((HERE / "inputs.json").read_text(encoding="utf-8")))
    path = HERE / "results.json"
    if args.check:
        check(json.loads(path.read_text(encoding="utf-8")), data)
        print("3321 checked")
    else:
        path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
