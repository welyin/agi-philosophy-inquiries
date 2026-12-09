"""Reconstruct fixed-measure valence derivatives and transport them on a matched trajectory."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
PORTS = ("mP", "mV", "fP", "fV")
# Measured rows only, without the interpolated rows. In the quenched ensemble
# the common sqrt(t0) in the two decay columns is constant during a valence scan.
# Each tuple gives label, t0/a², a*mu_star, and (a*mu, am_P, am_V, sqrt(t0)f_P, sqrt(t0)f_V).
SCANS = [
    ("qN", 4.4329, .17632, [
        (.16, .806508, .85216, .26314, .2838),
        (.17, .838522, .88224, .26967, .2881),
        (.18, .870096, .91204, .27618, .2924)]),
    ("qP", 9.037, .12235, [
        (.11, .56074, .59454, .25394, .2799),
        (.12, .59373, .62562, .26208, .2857),
        (.13, .62619, .65634, .26994, .2911)]),
    ("qW", 21.925, .07798, [
        (.07, .35943, .38103, .2494, .2779),
        (.08, .39294, .41247, .2607, .2857),
        (.09, .42573, .44361, .2715, .2933)]),
    ("qX", 39.41, .05771, [
        (.056, .28218, .29755, .25480, .2801),
        (.058, .288920, .30389, .25780, .2822),
        (.060, .295621, .31022, .26073, .2842)]),
]
# ALPHA 2021, Table 4. Ordered as above.
VALENCE = (.67553, .6060, .3233, .2058)
VALENCE_ERR = (.00042, .0013, .0019, .0081)
FULL = (.6996, .665, .547, .66)
FULL_ERR = (.0081, .031, .099, .26)
GLUE = .1276  # Perturbative derivative of the matched YM Lambda near Mc, not a lattice datum.
GLUE_ERR = .0002
# Finite-a, full-theory central values from the simulated and linearly corrected
# rows of 2019 Table 6. Each triple is (a*mu, t0/a², a*mP).
FULL_SHIFT = {
    "O": ((.13095, 6.561, .68929), (.13714, 6.445, .7117)),
    "P": ((.1132, 9.105, .59421), (.11482, 9.070, .6001)),
}


def derivative(rows, target, col):
    lo, mid, hi = rows
    step = hi[0] - mid[0]
    assert math.isclose(step, mid[0] - lo[0])
    linear = (hi[col] - lo[col]) / (2 * step)
    quadratic = (hi[col] + lo[col] - 2 * mid[col]) / (2 * step**2)
    shift = target - mid[0]
    val = mid[col] + linear * shift + quadratic * shift**2
    return target * (linear + 2 * quadratic * shift) / val


def intercept(x, y):
    xbar, ybar = sum(x) / len(x), sum(y) / len(y)
    slope = sum((a-xbar)*(b-ybar) for a, b in zip(x, y)) / sum((a-xbar)**2 for a in x)
    return ybar - xbar * slope


def transport(valence_slopes):
    return [GLUE + val / valence_slopes[0] * (FULL[0] - GLUE) for val in valence_slopes]


def calculate():
    full_shift = {}
    for label, (measured, retuned) in FULL_SHIFT.items():
        mu, t0, m_p = measured
        target, new_t0, new_m_p = retuned
        dt = (new_t0 - t0) / (target - mu)
        dm = (new_m_p - m_p) / (target - mu)
        eta_g, eta_p = -mu * dt / (2*t0), mu * dm / m_p
        assert 0 < eta_g < eta_p < 1
        full_shift[label] = {"simulated": measured, "linearly_corrected": retuned,
                             "eta_flow": eta_g, "eta_mP": eta_p, "eta_mP_sqrt_t0": eta_p-eta_g}
    coarse_to_fine = []
    for label, t0, target, rows in SCANS:
        slopes = [derivative(rows, target, col) for col in range(1, 5)]
        coarse_to_fine.append({"ensemble": label, "a2_over_t0": 1 / t0, "log_slopes": slopes})
    extrapolations = {}
    for start in [0, 1]:
        subset = coarse_to_fine[start:]
        x = [row["a2_over_t0"] for row in subset]
        slopes = [intercept(x, [row["log_slopes"][j] for row in subset]) for j in range(4)]
        extrapolations[str(len(subset))] = {"valence_slopes": slopes, "matched": transport(slopes)}
    matched = transport(VALENCE)
    holdouts = {}
    for i in range(1, 4):
        ratio = VALENCE[i] / VALENCE[0]
        refit = (FULL[i] - ratio * FULL[0]) / (1 - ratio)
        # Triangle bound on linearized standard uncertainty, without correlations.
        ratio_err = (VALENCE_ERR[i] + abs(ratio)*VALENCE_ERR[0]) / VALENCE[0]
        pred_err = abs(1-ratio)*GLUE_ERR + abs(ratio)*FULL_ERR[0] + abs(FULL[0]-GLUE)*ratio_err
        inferred_err = ((FULL_ERR[i]+abs(ratio)*FULL_ERR[0])/abs(1-ratio)
                        + abs(FULL[i]-FULL[0])*ratio_err / (1-ratio)**2)
        holdouts[PORTS[i]] = {
            "full_slope": FULL[i], "full_reported_error": FULL_ERR[i],
            "matched_from_published_valence": matched[i],
            "linear_prediction_sd_upper_without_covariance_or_EFT_error": pred_err,
            "full_minus_matched": FULL[i] - matched[i],
            "full_minus_rigid_full_theory_P_clock": FULL[i] - FULL[0],
            "glue_slope_from_pair_only": refit, "inverse_error_amplification": 1 / abs(1 - ratio),
            "linear_inferred_sd_upper_without_covariance_or_EFT_error": inferred_err,
        }
    table4 = (.6996, .6406, .4003, .3010)
    assert max(abs(a-b) for a,b in zip(matched, table4)) < .0012
    for fit in extrapolations.values():
        assert max(abs(a-b) for a,b in zip(fit["matched"], matched)) < .014
    assert holdouts["mV"]["inverse_error_amplification"] > 9
    assert all(row["full_minus_matched"] > 0 for row in holdouts.values())
    return {"ports": list(PORTS), "full_finite_a_derivatives_from_retuning": full_shift,
            "raw_fixed_measure_scans": SCANS,
            "per_ensemble": coarse_to_fine, "unweighted_linear_a2_reconstructions": extrapolations,
            "published_valence_continuum": VALENCE, "full_P_clock": FULL[0],
            "input_perturbative_glue_slope": GLUE, "published_matched_table4": table4,
            "holdouts": holdouts,
            "quenched_fixed_measure_gluonic_log_derivative": 0,
            "sources": ["https://arxiv.org/pdf/1905.12971#page=22",
                        "https://arxiv.org/pdf/2105.12278#page=24",
                        "https://arxiv.org/pdf/2105.12278#page=20"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = HERE / "independent_results.json"
    payload = json.dumps(calculate(), ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if path.read_text(encoding="utf-8") != payload:
            raise SystemExit("independent results differ")
        print("3321 independent check passed")
    else:
        path.write_text(payload, encoding="utf-8")
