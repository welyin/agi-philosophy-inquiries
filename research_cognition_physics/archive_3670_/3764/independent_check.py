"""Independent calorimetry -> magnetic work check, units K, T and pJ."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parent
NODES, WEIGHTS = np.polynomial.legendre.leggauss(48)


def integrate(function, lower, upper):
    half = (upper - lower) / 2
    x = (upper + lower) / 2 + half * NODES
    return float(half * np.dot(WEIGHTS, function(x)))


def main(cfg):
    setup = cfg["calorimeter"]
    t0 = setup["temperature_K"]
    delta_c = setup["reported_isothermal_capacity_difference_pJ_K"]
    field = (setup["field_to_mT"] - setup["field_from_mT"]) * 1e-3
    curvature = delta_c / t0
    variation = cfg["design"]["smooth_curvature_variation"]
    rows = []
    for width in cfg["design"]["halfwidths_K"]:
        # Constant delta C, hence variable curvature. Closed-form and quadrature.
        integrand = lambda s: (width - np.abs(s)) * delta_c / (t0 + s)
        direct = integrate(integrand, -width, 0) + integrate(integrand, 0, width)
        analytic = delta_c * ((t0 + width) * math.log1p(width / t0)
                              + (t0 - width) * math.log1p(-width / t0))
        assert math.isclose(direct, analytic, rel_tol=1e-10)
        # Two locally smooth potentials: same delta C at the centre and same box-read.
        def profile(s):
            return 1 + variation * (s**4 - .6 * s**2)

        mean_capacity = integrate(lambda s: (t0 + width*s) * curvature * profile(s), -1, 1) / 2
        assert math.isclose(mean_capacity, delta_c, rel_tol=1e-12)
        unit_second = curvature * width**2
        weighted = integrate(lambda s: (1 - np.abs(s))*profile(s), -1, 0)
        weighted += integrate(lambda s: (1 - np.abs(s))*profile(s), 0, 1)
        assert math.isclose(weighted, 1 - variation/30, rel_tol=1e-12)
        # Integrate the alternative potential twice analytically, plus arbitrary
        # constant and linear terms, then sample its actual three energy readings.
        def potential(x):
            s = x / width
            return .23 + .4*x + unit_second * (
                s**2/2 + variation * (s**6/30 - .6*s**4/12))
        observed = potential(-width) + potential(width) - 2*potential(0.)
        assert math.isclose(observed, weighted*unit_second, rel_tol=1e-10)
        rows.append({
            "halfwidth_mK": width*1000,
            "constant_delta_C_only_three_work_contrast_aJ": direct*1e6,
            "per_work_absolute_error_ceiling_aJ_for_sign_in_that_example": abs(direct)*1e6/4,
            "two_profiles_same_central_and_uniform_box_read_pJ_per_K": mean_capacity,
            "constant_curvature_work_contrast_aJ": unit_second*1e6,
            "changed_curvature_work_contrast_aJ": observed*1e6,
            "changed_to_base_ratio": weighted,
        })
    # Independently eliminate gamma with several inputs and test against both printed laws.
    for gamma in np.linspace(0., .8, 17):
        normalized_t = np.sqrt((1-gamma)/(1+gamma))
        first = (1-gamma)**1.5*(1+gamma)**.5
        second = 4*normalized_t**3/(1+normalized_t**2)**2
        assert math.isclose(first, second, rel_tol=1e-12)
    return {
        "physical_magnetic_work_holdout_measured": cfg["physical_holdout_measured"],
        "ensemble_central_or_kernel_matched_work_curvature_pJ_per_K2": curvature,
        "field_averaged_moment_curvature_J_per_T_K2": 1e-12 * curvature/field,
        "single_ring_central_or_kernel_matched_work_curvature_aJ_per_K2": curvature*1e6/cfg["array_rings"],
        "example_windows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = main(json.loads((BASE/"independent_inputs.json").read_text(encoding="utf-8")))
    target = BASE/"independent_results.json"
    # Canonical figures keep last-bit BLAS differences out of the saved ledger.
    def rounded(v):
        if isinstance(v, float):
            return float(f"{v:.10g}")
        if isinstance(v, dict):
            return {k: rounded(x) for k,x in v.items()}
        if isinstance(v, list):
            return [rounded(x) for x in v]
        return v
    result = rounded(result)
    if args.check:
        assert result == json.loads(target.read_text(encoding="utf-8"))
        print("calorimetric cross-check, magnetic-work windows, invisible curvature: OK")
    else:
        if target.exists():
            raise FileExistsError(target)
        target.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
