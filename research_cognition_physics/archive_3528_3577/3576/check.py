"""Reproduce the trapped-plane thresholds and the finite-image holdout."""
import argparse
import json
from math import gamma, isclose, pi, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def lengths(a, b, cross):
    x = sqrt(b) / (sqrt(a) + sqrt(b))
    da = sqrt(a * b) + cross
    effective = 2 * x * (1 - x) * da
    minimum = (a * b - cross**2) / (a + b - 2 * cross)
    hard = a * x + b * (1 - x)
    hard_eigen = (hard + sqrt((a * x - b * (1-x))**2 + 4*cross**2*x*(1-x))) / 2
    return x, da, effective, minimum, hard, hard_eigen


def radial_trial(p, count, az, attraction, repulsion):
    slope = attraction / 2**(1/p + 0.5) - p*pi**1.5*az / (2*count)
    lhy = repulsion / 2.5**(1/p + 0.5)
    peak = (2*max(slope, 0)/(3*lhy))**2
    if peak == 0:
        return {"binding_per_particle_in_hbar2_per_m_um2": 0.0}
    radius = sqrt(count / (pi**1.5*az*peak*gamma(1 + 1/p)))
    moment_width = radius*sqrt(gamma(2/p)/gamma(1/p))
    return {"shape_power_p": p, "peak_in_1e14_cm3": peak/100,
            "rms_radial_width_um": moment_width,
            "gaussian_moment_inferred_peak_in_1e14_cm3": count/(pi**1.5*az*moment_width**2)/100,
            "binding_per_particle_in_hbar2_per_m_um2": slope*peak/3}


def best_trial(count, az, attraction, repulsion):
    def value(p):
        return radial_trial(p, count, az, attraction, repulsion)["binding_per_particle_in_hbar2_per_m_um2"]
    # Scan before refining to avoid mistaking an unbound branch for a maximum.
    grid = [0.35 + 0.025*i for i in range(227)]
    center = max(range(1, len(grid)-1), key=lambda i: value(grid[i]))
    lo, hi = grid[center-1], grid[center+1]
    for _ in range(42):
        left, right = (2*lo+hi)/3, (lo+2*hi)/3
        if value(left) < value(right):
            lo = left
        else:
            hi = right
    return radial_trial((lo+hi)/2, count, az, attraction, repulsion)


def compute(d):
    az = d["axial_length_um"]
    bohr = d["length_unit_um_per_a0"]
    norm = d["townes_critical_coupling"]
    common_error = d["absolute_common_count_calibration_fraction"]
    def threshold(a):
        return norm*az/(sqrt(8*pi)*abs(a)*bohr)
    rows = []
    for field, a, b, cross, obs in d["field_rows"]:
        x, da, effective, minimum, hard, hard_eigen = lengths(a, b, cross)
        rows.append({"field_G": field, "observed_Nc": obs, "delta_a_a0": da, "x1": x,
                     "a_eff_a0": effective, "most_attractive_a0": minimum,
                     "Townes_fixed_composition": threshold(effective),
                     "Townes_any_composition_lower": threshold(minimum),
                     "Gaussian_fixed_composition": threshold(effective)*2*pi/norm,
                     "observed_over_Townes": obs/threshold(effective)})
    ratios = [r["observed_over_Townes"] for r in rows]
    smallest, largest = min(ratios), max(ratios)
    obs = d["density_run"]
    field, a, b, cross, nc = next(r for r in d["field_rows"] if r[0] == obs["field_G"])
    _, _, eff, _, hard, hard_eigen = lengths(a, b, cross)
    attraction = 2*pi*abs(eff)*bohr
    repulsion = 256*sqrt(pi)/15*(hard*bohr)**2.5
    total = obs["total_count"]
    density = obs["fitted_peak_in_1e14_cm3"]
    profiles = {"gaussian": radial_trial(1, total, az, attraction, repulsion),
                "vary_shape": best_trial(total, az, attraction, repulsion),
                "positive_hard_eigenvalue_gaussian": radial_trial(1, total, az, attraction,
                                                 repulsion*(hard_eigen/hard)**2.5)}
    ratio_grid = []
    for step in range(101):
        gain = 1 + common_error*(2*step/100-1)
        model = radial_trial(1, total*gain, az, attraction, repulsion)
        ratio_grid.append(model["peak_in_1e14_cm3"]/(density*gain))
    # Piecewise linear field calibration, true interpolation inside the table.
    center = 1
    def weakest_bound_with_field_and_width():
        tests = []
        fc, *_, _nc = d["field_rows"][center]
        for neighbor in [center-1, center+1]:
            first, last = d["field_rows"][center], d["field_rows"][neighbor]
            share = d["field_uncertainty_G"]/abs(last[0]-fc)
            params = [first[i] + share*(last[i]-first[i]) for i in (1,2,3)]
            tests.append(threshold(lengths(*params)[3])*(az-d["axial_width_error_um"])/az)
        return min(tests)
    new_count = d["proposed_count_at_reference_field"]
    factor = (1 - nc/new_count)/(1 - nc/total)
    models = []
    for power in (2.5, 3):
        relative = factor**(1/(power-2))
        models.append({"core_energy_power":power, "predicted_peak_in_1e14_cm3": density*relative,
                       "predicted_width_over_reference_width": sqrt(new_count/total/relative)})
    min_bound = weakest_bound_with_field_and_width()
    assert min_bound > (1+common_error)*d["field_rows"][center][-1]
    assert profiles["vary_shape"]["binding_per_particle_in_hbar2_per_m_um2"] >= profiles["gaussian"]["binding_per_particle_in_hbar2_per_m_um2"]
    return {"field_scan": rows,
            "common_gain_minimax": {"gain":2/(largest+smallest), "best_worst_fractional_error":(largest-smallest)/(largest+smallest)},
            "at_56_395_G_sensitivity": {"min_bound_at_two_field_offsets_and_low_az": min_bound,
                              "observed_with_plus_25pct_gain": (1+common_error)*d["field_rows"][center][-1]},
            "reference_finite_density": {"bulk_zero_pressure_in_1e14_cm3": (2*attraction/(3*repulsion))**2/100,
                                     "observed_width_from_fit_um":sqrt(total/(pi**1.5*az*density*100)),
                                     "trial_models": profiles,
                                     "joint_count_gain_grid_gaussian_peak_ratio_range":[min(ratio_grid),max(ratio_grid)]},
            "prospective_once_calibrated_models_at_new_count": models}


def compare(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
    return isclose(a, b, rel_tol=7e-8, abs_tol=1e-9)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    data = compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig")))
    target = HERE/"results.json"
    if args.check:
        if not compare(data, json.loads(target.read_text(encoding="utf-8"))):
            raise SystemExit("3576 results differ")
        print("3576 OK")
    else:
        target.write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
