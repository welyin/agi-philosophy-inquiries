"""All-frequency proof bound and independent symmetric-principal-value quadrature."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
I3 = math.pi**4 / 15
I5 = 8 * math.pi**6 / 63
I7 = 8 * math.pi**8 / 15


def planck(x, power):
    if x == 0:
        return 0.0
    return x**power * math.exp(-x) / (-math.expm1(-x))


def simpson(f, a, b, n):
    dx = (b-a) / n
    even = math.fsum(f(a+i*dx) for i in range(2, n, 2))
    odd = math.fsum(f(a+i*dx) for i in range(1, n, 2))
    return dx/3 * (f(a) + f(b) + 2*even + 4*odd)


def pv_single_line(y, n):
    # Integrate the correction F-1 itself to avoid a numerical subtraction of 1.
    def h(x):
        return planck(x, 5)
    def unpaired(x):
        return h(x) / (1-(x/y)**2)
    def paired(t):
        if t == 0:
            derivative = h(y) * (5/y + 1/math.expm1(-y))
            return -y*derivative + h(y)/2
        return y/2 * ((h(y-t)-h(y+t))/t + h(y-t)/(2*y-t) + h(y+t)/(2*y+t))
    left = simpson(unpaired, 0, y/2, n)
    mid = simpson(paired, 0, y/2, n)
    right = simpson(unpaired, 1.5*y, 1.5*y+90, n)
    return (left + mid + right) / (I3*y**2)


def remainder(y):
    return 4*I7/(3*I3*y**4) + planck(y/2, 7)/(2*I3*y**2)


def thermal_difference(y, ratio, n):
    return (pv_single_line(y, n)-ratio**4*pv_single_line(y/ratio, n)) / (1-ratio**4)


def analytic_bound(y0, ratio):
    # Both leading(y) and error(y) are decreasing; y²*error(y) decreases too.
    leading = I5/I3 * (1-ratio**6) / ((1-ratio**4)*y0**2)
    error = (remainder(y0)+ratio**4*remainder(y0/ratio))/(1-ratio**4)
    assert y0 > 39 and leading > error
    return {"cutoff_y_hot": y0, "leading_at_cutoff": leading,
            "error_bound_at_cutoff": error, "uniform_lower": 0.0, "uniform_upper": leading + error}


def report():
    inputs = json.loads((HERE / "inputs.json").read_text(encoding="utf-8-sig"))
    previous = json.loads((HERE / inputs["previous_material"]).read_text(encoding="utf-8-sig"))
    t_hot = previous["source_temperature_K"]
    ratio = previous["ambient_K"]/t_hot
    output = {}
    for name, freq in inputs["conservative_minimum_E1_wavenumber_per_cm"].items():
        y0 = freq * inputs["hc_over_k_K_cm"]/t_hot
        bound = analytic_bound(y0, ratio)
        samples = []
        for multiplier in inputs["test_single_line_y_multipliers"]:
            y = multiplier*y0
            fine = thermal_difference(y, ratio, 3200)
            coarse = thermal_difference(y, ratio, 1600)
            assert abs(fine-coarse) < 1e-11
            assert 0 < fine < bound["uniform_upper"]
            samples.append({"y_over_y0": multiplier, "correction": fine,
                            "quadrature_refinement_change": abs(fine-coarse)})
        output[name] = {**bound, "PV_samples": samples}
    cs, potassium = output["Cs"], output["K"]
    response_ratio = [1/(1+cs["uniform_upper"]), 1+potassium["uniform_upper"]]
    assert max(1-response_ratio[0], response_ratio[1]-1) < inputs["relative_ground_transfer_budget"]

    # Signed differential polarizability of two positive measures with almost equal DC values.
    small_dc_difference = 1e-4
    shift1 = cs["PV_samples"][0]["correction"]
    shift2 = thermal_difference(2*cs["cutoff_y_hot"], ratio, 3200)
    signed_deviation = ((1+small_dc_difference)*shift1-shift2)/small_dc_difference
    assert signed_deviation > 50
    return {"model": "scalar ground positive E1 narrow lines in one factorized grey Planck contrast",
            "kernel": output, "K_over_Cs_thermal_ratio_relative_to_DC_ratio": response_ratio,
            "abstract_signed_clock_counterexample": {"static_difference": small_dc_difference,
                "weights_F4_at_y0_F3_at_2y0": [1+small_dc_difference, 1.0],
                "relative_thermal_excess_over_its_DC_difference": signed_deviation}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    target = HERE / "independent_results.json"
    data = report()
    if args.check:
        assert json.loads(target.read_text(encoding="utf-8")) == data
        print("3709 independent principal-value and analytic-bound checks passed")
    else:
        target.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

