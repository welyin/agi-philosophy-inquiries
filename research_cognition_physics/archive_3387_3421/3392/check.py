"""Recompute source calibration, instrument windows and a projection counterexample."""

import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def unit(vector):
    return [x / math.sqrt(sum(y * y for y in vector)) for x in vector]


def window(center, left, right, sigma):
    width = math.sqrt(2.0) * sigma
    a, b = (left - center) / width, (right - center) / width
    if a >= 0:
        return (math.erfc(a) - math.erfc(b)) / 2
    if b <= 0:
        return (math.erfc(-b) - math.erfc(-a)) / 2
    return (math.erf(b) - math.erf(a)) / 2


def calculate(inputs):
    exp = inputs["reported_experiment"]
    cal = inputs["local_calibration"]
    assumptions = inputs["analysis_assumptions"]
    j, l, s = (cal[key] for key in ("J", "L", "S"))
    gj = 1 + (j * (j + 1) + s * (s + 1) - l * (l + 1)) / (2 * j * (j + 1))
    g = 2 * gj * cal["absolute_mJ_doublet"]
    coef = g * cal["muB_meV_per_T"]
    proj = [sum(x * y for x, y in zip(unit(exp["field_direction"]), unit(axis)))
            for axis in cal["local_axis_directions"]]
    sigma = exp["elastic_FWHM_meV_approx"] / math.sqrt(8 * math.log(2))
    windows = exp["energy_windows_meV"]
    w = windows[1][1]

    def central(energy):
        return window(energy, -w, w, sigma)

    rows = []
    for field in exp["field_T"]:
        shifts = [field * coef * abs(v) for v in proj]
        upper = max(shifts)
        peak = math.exp(-0.5 * (upper / sigma) ** 2)
        row = {"B_T": field, "tri_kag_local_splitting_meV": [shifts[0], shifts[1]],
               "initial_zero_line_min_peak_ratio": peak,
               "initial_zero_line_equal_sublattice_peak_ratio": sum(
                   math.exp(-0.5 * (x / sigma) ** 2) for x in shifts) / len(shifts),
               "upward_max_shift_window_fractions": [window(upper, lo, hi, sigma) for lo, hi in windows],
               "central_window_min_retention_for_intrinsic_halfwidth": [
                   central(r + upper) / central(r) for r in assumptions["intrinsic_halfwidth_options_meV"]]}
        rows.append(row)
    weak = next(row for row in rows if row["B_T"] == exp["field_weakening_low_window_T_approx"])
    r_peak = weak["initial_zero_line_min_peak_ratio"]
    raw = exp["raw_near_zero_arb_approx"]
    contrast = exp["zero_field_excess_near_zero_arb_approx_range"]
    retained = assumptions["illustrative_retained_fraction_for_sensitivity"]

    # If S_B >= r S_0 but D_B <= f D_0 for D=S-S_ref,
    # then S_0 >= (1-f)D_0/(1-r), independently of the background.
    def required_ref_fraction(fraction):
        return [max(0, (r_peak - fraction) / (1 - r_peak)) * d / raw for d in contrast]

    angle = math.pi * assumptions["representative_ED_angle_over_pi"]
    n = (math.sin(angle), math.cos(angle))
    orth = (n[1], -n[0])
    # A field-allowed cross spectrum turns on at fixed diagonals.
    xx, zz, xz = orth[0] ** 2, orth[1] ** 2, orth[0] * orth[1]
    zero = n[0] ** 2 * xx + n[1] ** 2 * zz
    finite = sum(v * w for v, w in zip(n, orth)) ** 2
    assert abs(zero + 2 * n[0] * n[1] * xz - finite) < 1e-14
    assert abs(xx * zz - xz * xz) < 1e-14
    assert max(abs(x - y) for x, y in zip(proj, [1, -1/3, -1/3, -1/3])) < 1e-14
    # The minimum used in the theorem is attained at the outward endpoint.
    for intrinsic in assumptions["intrinsic_halfwidth_options_meV"]:
        bound = central(intrinsic + coef * weak["B_T"]) / central(intrinsic)
        for ie in range(31):
            e = (2 * ie / 30 - 1) * intrinsic
            for idelta in range(31):
                delta = (2 * idelta / 30 - 1) * coef * weak["B_T"]
                assert central(e + delta) / central(e) + 1e-12 >= bound
    return {"lande_gJ": gj, "effective_local_g_parallel": g,
            "local_meV_per_T": coef, "signed_projections": proj,
            "resolution_sigma_meV": sigma, "kBT_meV": cal["kB_meV_per_K"] * exp["temperature_K_approx"],
            "fields": rows, "comparison_at_weak_field": {
                "illustrative_half_loss_min_reference_peak_as_fraction_raw": required_ref_fraction(retained),
                "complete_loss_min_reference_peak_as_fraction_raw": required_ref_fraction(0),
                "rigid_null_max_absolute_peak_drop_if_reference_signal_zero_arb": [(1-r_peak)*d for d in contrast],
                "required_meV_shift_to_halve_central_peak": sigma * math.sqrt(2 * math.log(2))},
            "neutron_port_same_diagonals_example": {"xx": xx, "zz": zz, "xz_0T": 0,
                "xz_finite": xz, "trace": xx + zz, "measured_before": zero, "measured_after": finite}}


def rounded(value):
    if isinstance(value, float):
        return float(format(value, ".12g"))
    if isinstance(value, list):
        return [rounded(x) for x in value]
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = rounded(calculate(json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))))
    output = ROOT / "results.json"
    if args.check:
        if data != json.loads(output.read_text(encoding="utf-8")):
            raise SystemExit("3392: results mismatch")
        print("3392 OK")
    else:
        output.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
