"""BEST two-zone two-prompt-energy contrast, including finite-size interval bounds."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def ratio_interval(a, b):
    return np.array([a[0] / b[1], a[1] / b[0]])


def geometry_contrast(p, padded, widths, delta):
    m, dm = (np.array(p[key]) for key in ("ga_mass_t_in_out", "ga_mass_t_width"))
    lens, dl = (np.array(p[key]) for key in ("effective_length_m_in_out", "length_width_m"))
    rho, dr = p["ga_density_t_m3"], p["ga_density_width"]
    low_mu = (m-widths*dm) / (4*math.pi*(rho+widths*dr)*(lens+widths*dl))
    high_mu = (m+widths*dm) / (4*math.pi*(rho-widths*dr)*(lens-widths*dl))
    diameters = (p["conservatively_padded_baseline_bounds_m"] if padded else
                 [p["inner_sphere_diameter_m"],
                  math.hypot(p["outer_cylinder_diameter_m"], p["outer_cylinder_height_m"])])
    k, amp = p["phase_factor_for_m_MeV_eV2"]*delta, p["example_extension_amplitude"]
    bands = []
    for mu_min, mu_max, dmax in zip(low_mu, high_mu, diameters):
        assert 0 < mu_min <= mu_max < dmax**2
        row = []
        for elo, ehi in p["E_MeV_by_group"]:
            assert k*dmax/elo < math.pi/2
            osc_low = mu_min * (math.sin(k*dmax/ehi)/dmax)**2
            osc_high = math.sin(k*math.sqrt(mu_max)/elo)**2
            row.append([1 - amp*osc_high, 1 - amp*osc_low])
            # Two extremal probability measures for the moment problem.
            for mu in (mu_min, mu_max):
                A = (k/elo)**2
                b = np.linspace(0, dmax**2, 151)
                f = np.sin(np.sqrt(A*b))**2
                assert np.all(f + 1e-12 >= b/dmax**2 * f[-1])
                assert np.all(np.diff(f, n=2) <= 1e-13)
                assert (mu/dmax**2)*f[-1] <= math.sin(k*math.sqrt(mu)/elo)**2 + 1e-12
        bands.append(row)
    high_zone_ratio = ratio_interval(bands[1][1], bands[0][1])
    low_zone_ratio = ratio_interval(bands[1][0], bands[0][0])
    return {"second_moment_intervals_m2": np.column_stack((low_mu, high_mu)),
            "survival_intervals_zone_then_group_low_high": np.array(bands),
            "double_ratio": ratio_interval(high_zone_ratio, low_zone_ratio)}


def calculate(p):
    delta = p["example_extension_delta_m2_eV2"]
    nominal = geometry_contrast(p, False, 0, delta)
    robust = geometry_contrast(p, True, 1, delta)
    null = geometry_contrast(p, True, 1, 0)
    assert np.allclose(null["double_ratio"], 1)
    low_side = robust["double_ratio"][0]
    table1 = np.array([[0.2, 0.8], [0.2, 0.8]])
    table2 = np.array([[0.2, 0.8], [0.3, 0.7]])
    rates = np.array(p["aggregate_best_Ge_capture_rates_per_day"])
    tables = [rates[:, None] * frac for frac in (table1, table2)]
    assert np.allclose(tables[0].sum(axis=1), tables[1].sum(axis=1))
    def double_ratio(t):
        return t[0, 0]*t[1, 1]/(t[0, 1]*t[1, 0])
    n = sum(p["source_assigned_combined_fit_counts_for_scale_only"])
    def clean(o):
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        if isinstance(o, list):
            return [clean(v) for v in o]
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items()}
        if isinstance(o, float):
            return float(format(o, ".12g"))
        return o
    return clean({"round": p["round"], "nominal": nominal, "padded_geometry_one_width": robust,
        "null_double_ratio": null["double_ratio"],
        "minimum_response_calibration_target_for_disjoint_null_and_extension_per_cell_fraction":
                    low_side**(1/8)-1,
        "limiting_ideal_log_ratio_standard_error_if_only_old_number_of_events": 4/math.sqrt(n),
        "ideal_mean_number_for_one_log_sigma_at_lower_contrast": 16/math.log(low_side)**2,
        "central_ground_prompt_keV_groups": 1000*np.array(p["E_MeV_by_group"])-p["mass_threshold_keV"],
        "illustrative_tables_with_real_aggregate_margins_only": tables,
        "counterexample_double_ratios": [double_ratio(t) for t in tables]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    inp = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    data = (json.dumps(calculate(inp), indent=2, allow_nan=False) + "\n").encode("utf8")
    target = HERE / "results.json"
    if args.check:
        if target.read_bytes() != data:
            raise SystemExit("2370 result mismatch")
    else:
        with target.open("xb") as out:
            out.write(data)
    print("2370", hashlib.sha256(data).hexdigest()[:12])
