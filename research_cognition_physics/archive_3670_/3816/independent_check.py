"""Reproduce the reported torque-sensor checks. No trace or image digitization."""

import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def free_beam_roots(count):
    # cos(x) = sech(x) avoids a large hyperbolic cosine in the residual.
    def residual(x):
        return math.cos(x) - 1 / math.cosh(x)

    roots = []
    for n in range(1, count + 1):
        lo, hi = n * math.pi, (n + 1) * math.pi
        for _ in range(56):
            mid = (lo + hi) / 2
            if residual(lo) * residual(mid) <= 0:
                hi = mid
            else:
                lo = mid
        roots.append((lo + hi) / 2)
    return roots


def round_numbers(x):
    if isinstance(x, dict):
        return {k: round_numbers(v) for k, v in x.items()}
    if isinstance(x, list):
        return [round_numbers(v) for v in x]
    return round(x, 9) if isinstance(x, float) else x


def calculate(inp):
    py = inp["fast_permalloy_2024"]
    freq = py["mode_frequencies_MHz"]
    volts, bars = py["high_field_voltage_uV"], py["reported_voltage_halfwidth_uV"]
    ia, ib = py["voltage_calibration_indices"]
    a, b = volts[ia], volts[ib]
    voltage_tests = []
    for i in py["voltage_holdout_indices"]:
        t = (freq[i] - freq[ia]) / (freq[ib] - freq[ia])

        def interpolate(left, right):
            return math.exp((1-t)*math.log(left) + t*math.log(right))

        pred = interpolate(a, b)
        low = interpolate(a-bars[ia], b-bars[ib])
        high = interpolate(a+bars[ia], b+bars[ib])
        voltage_tests.append({
            "MHz": freq[i], "pred_uV": pred, "endpoint_box_uV": [low, high],
            "reported_uV": [volts[i]-bars[i], volts[i]+bars[i]],
            "relative_error_pred_over_observed_minus_one": pred/volts[i]-1,
            "boxes_disjoint": high < volts[i]-bars[i] or low > volts[i]+bars[i],
        })
    beam = py["uniform_free_beam"]
    length = beam["length_um"] * 1e-6
    moment = beam["width_nm"]*1e-9*(beam["thickness_nm"]*1e-9)**3/12
    factor = math.sqrt(beam["young_modulus_GPa"]*1e9*moment*length/(beam["mass_pg"]*1e-15))
    roots = free_beam_roots(4)
    absolute = [x*x*factor/(2*math.pi*length**2*1e6) for x in roots]
    flex = freq[1:]
    scaled = [flex[0]*(x/roots[0])**2 for x in roots[1:]]
    pickup = {}
    for axis in ("z", "y"):
        off = py[f"pickup_{axis}_no_chip_uV"]
        on = py[f"pickup_{axis}_with_chip_uV"]
        pickup[axis] = [a/b-1 for a, b in zip(on, off)]

    yig = inp["mori_yig_2020"]
    f = yig["frequency_nominal_MHz"]*1e6
    h, dh = yig["crossover_A_per_m"]
    r, dr = yig["rf_field_ratio_y_over_z"]
    c, dc = yig["coefficient_m_per_C"]
    g = f*r/(h*c)
    example = inp["two_patch_example"]
    allocation = example["allocation_central_rim_mount"]
    w = example["weights"]
    response = [[sum(a*b for a,b in zip(row,j)) for row in w] for j in allocation]
    # Inverse of [[1,1/2],[1,-1]], with total input set to unity.
    e = example["assumed_max_abs_error_per_normalized_reading"]
    inferred = [[(2*d+s)/3, 2*(d-s)/3, 1-(4*d-s)/3] for d,s in response]
    assert all(abs(sum(j)-1)<1e-12 for j in allocation)
    assert all(abs(a-b)<1e-12 for row, true in zip(inferred,allocation) for a,b in zip(row,true))
    assert response[0][0] == response[1][0] and response[0][1] != response[1][1]
    assert all(x["boxes_disjoint"] for x in voltage_tests)
    assert abs(g-yig["published_g_prime"][0]) < 0.02
    return round_numbers({
        "free_beam_roots": roots, "geometry_only_MHz": absolute,
        "holdout_after_flexural_20p8_MHz_calibration": scaled,
        "relative_error_holdout_flexural": [v/ref-1 for v,ref in zip(scaled,flex[1:])],
        "high_field_gain_low_over_high_voltage_ratio": a/b,
        "high_field_ratio_endpoint_box": [(a-bars[ia])/(b+bars[ib]), (a+bars[ia])/(b-bars[ib])],
        "exponential_slope_per_MHz": math.log(b/a)/(freq[ib]-freq[ia]),
        "voltage_holdouts": voltage_tests, "pickup_chip_over_no_chip_minus_one": pickup,
        "YIG_g_prime_reconstruction": g,
        "YIG_g_prime_linearized_independent_uncertainty": g*math.sqrt((dr/r)**2+(dh/h)**2+(dc/c)**2),
        "YIG_input_rectangle_no_joint_confidence_interpretation": [f*(r-dr)/((h+dh)*(c+dc)),f*(r+dr)/((h-dh)*(c-dc))],
        "two_patch_readings": response, "two_patch_reconstructed_shares": inferred,
        "two_patch_absolute_error_caps_central_rim_mount": [e,4*e/3,5*e/3],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    results = calculate(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8")))
    target = HERE/"independent_results.json"
    if args.check:
        if results != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("frozen independent results differ")
        print("3816 independent check passed")
    else:
        target.write_text(json.dumps(results, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
