"""Finite-interval washout and retrospective tests of published thermal calculations."""

import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    if isinstance(x, float):
        return round(x, 11) + 0.0
    return x


def run(cfg):
    lattice = cfg["AR2023"]
    warm0, cool0 = lattice["older_temperatures_GeV_as_quoted"]
    warm1, cool1 = lattice["new_temperatures_GeV"]
    z1, z2 = lattice["ln_Gamma_over_T4"]
    fit = cfg["Benso2026"]
    b, _ = fit["mean_slope_per_GeV_intercept"]
    (v, cross), (cross2, u) = fit["published_fit_covariance_eq_2_33"]
    assert cross == cross2 and v*u-cross**2 > 0
    lam = fit["appendix_A_12_prefactor_GeV"]
    design = cfg["finite_response"]
    final = design["terminal_temperature_GeV"]
    level = design["joint_ellipse_radius"]
    width = design["endpoint_jitter_GeV"]
    panels = design["quadrature_intervals"]
    windows = design["cold_hot_windows_GeV"]
    assert windows[0][1]+width < windows[1][0]-width
    assert b - 2/final - level*math.sqrt(v) > 0

    def survival(t, edge=0, rule="mid"):
        # edge +/- 1 are envelopes valid simultaneously for every coefficient in the ellipse.
        # For monotone k, left/right Riemann sums enclose each integral.
        dt = (t-final)/panels
        shift = {"mid": .5, "left": 0., "right": 1.}[rule]
        def hazard(i):
            x = final + dt*(i+shift)
            radius = level*math.sqrt(v*x*x + 2*cross*x + u)
            return lam*math.exp(b*x + edge*radius)/x**2
        return math.exp(-dt*math.fsum(hazard(i) for i in range(panels)))

    def enclosing_gain(l, h):
        # lower survival uses largest rate and a quadrature upper bound; upper is converse.
        lower = survival(l+width, +1, "right") - survival(h-width, -1, "left")
        upper = survival(l-width, -1, "left") - survival(h+width, +1, "right")
        # Outward reporting at six decimal places.
        return [math.floor(lower*1e6)/1e6, math.ceil(upper*1e6)/1e6]

    values = []
    for l, h in windows:
        s_l, s_h = survival(l), survival(h)
        bracket = enclosing_gain(l, h)
        gain = s_l - s_h
        assert 0 < bracket[0] < gain < bracket[1] < 1
        values.append({"window_cold_hot_GeV":[l,h], "survival_at_ends":[s_l,s_h],
                       "positive_difference":gain,"covariance_and_timing_enclosure":bracket})

    est = cfg["EST2017"]
    assert est["dM_GeV"][-1] == 1e-11 and est["X_omega"] == [1,3,5,10]
    assert all(len(m) == 5 and all(len(row) == 4 for row in m) for m in [est["IH"],est["NH"]])
    holdout = est["NH"][-1]
    training = [i for row in est["IH"]+est["NH"][:-1] for i in row]
    def minimax(low, high):
        return 2/(low+high), (high-low)/(high+low)
    k_train, train_error = minimax(min(training),max(training))
    k_all, all_error = minimax(min(training+holdout),max(training+holdout))
    half = est["printed_rounding_halfwidth"]
    _, robust_error = minimax(min(training+holdout)+half,max(training+holdout)-half)
    assert abs(max(abs(k_all*r-1) for r in training+holdout)-all_error) < 1e-12
    ht2 = fit["Yukawa_squared_examples_eq4_10"]["tau"]
    hm2 = fit["Yukawa_squared_examples_eq4_10"]["mu"]
    flavor = [{"X":x, "B_over_d":(ht2-hm2)*f, "conditional_rate_sd":(ht2-hm2)*df}
              for x, _, _, f, df in fit["table2"]]
    assert all(row["B_over_d"] > 0 for row in flavor)
    return rounded({
        "published_lattice_crossing_check": {
            "training_warm_shift_GeV": warm1-warm0, "heldout_cool_prediction_GeV":cool0+warm1-warm0,
            "heldout_cool_in_paper_GeV":cool1, "residual_GeV":cool1-(cool0+warm1-warm0),
            "new_two_point_inverse_GeV":(z1-z2)/(warm1-cool1),
            "old_two_point_inverse_GeV":(z1-z2)/(warm0-cool0)},
        "finite_zero_field_response": values,
        "sharp_central_minimax_error_any_single_jump_free_gain":min(row["positive_difference"] for row in values),
        "lower_bound_error_for_whole_declared_ellipse_and_timing":min(row["covariance_and_timing_enclosure"][0] for row in values),
        "zero_total_e_mu_tau_0_minus_d_plus_d":flavor,
        "published_HNL_table1": {
             "training_count":len(training), "training_extremes":[min(training),max(training)],
             "training_best_gain":k_train, "training_error":train_error,
             "heldout_NH_smallest_mass_splitting_ratios":holdout,
             "heldout_errors_after_training":[k_train*i-1 for i in holdout],
             "all40_best_gain":k_all, "all40_minimax_error":all_error,
             "minimax_lower_bound_with_printing_roundoff":robust_error}
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    config = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    raw = (json.dumps(run(config), ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
    target = HERE/"results.json"
    if args.check:
        assert target.read_bytes() == raw
    else:
        target.write_bytes(raw)
    print("2263", hashlib.sha256(raw).hexdigest()[:12])
