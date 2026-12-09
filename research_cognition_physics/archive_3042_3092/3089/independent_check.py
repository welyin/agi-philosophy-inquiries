"""Endpoint energy, independent molecular-ion readout and a finite-window witness."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def run():
    # FT-DT, EPJC (2020), sections 4.2 and 5.5; the chemical correction is rounded.
    older_mass_gap, older_dt_q, later_mass_gap = 18592.01, 18575.71, 18592.071
    dt_q = later_mass_gap - (older_mass_gap - older_dt_q)
    observed_dt_q = 18576.5
    # At a vanishing neutrino mass, relativistic two-body recoil at the endpoint.
    e_mass = 510998.95
    atomic_mass_unit = 931494102.42
    def electron_endpoint(q, daughter_u):
        parent = daughter_u * atomic_mass_unit + e_mass + q
        return q - q * (q + 2 * e_mass) / (2 * parent)

    # Approximate mass numbers suffice here; the two isotopes are different sources.
    recoil_dt = dt_q - electron_endpoint(dt_q, 5.0)
    q_t2 = later_mass_gap - 16.2967
    recoil_t2 = q_t2 - electron_endpoint(q_t2, 6.0)
    # TRIMS PRL (2020), table III and final paragraph.
    bound = {"HT": 0.5651, "TT": 0.503}
    # Two positive conditional distributions on the same five illustrative levels.
    levels = [0., 0.1, 0.2, 0.3, 0.4]
    first = [0.25, 0.1875, 0.0, 0.5625, 0.]
    second = [0.25, 0.0, 0.5625, 0., 0.1875]
    def moment(weights, power):
        return sum(p * x**power for p, x in zip(weights, levels))
    for power in (0, 1, 2):
        assert math.isclose(moment(first, power), moment(second, power), abs_tol=1e-14)
    def density(weights, w):
        return sum(p * max(0., w-x)**2 for p, x in zip(weights, levels))
    def integral(weights, w):
        return sum(p * max(0., w-x)**3 / 3 for p, x in zip(weights, levels))
    for w in [0.4, 0.5, 0.9, 2.0, 10.]:
        assert math.isclose(density(first, w), density(second, w), rel_tol=1e-12)
    window = 0.25
    r1 = bound["TT"] * integral(first, window)
    r2 = bound["TT"] * integral(second, window)
    return {
        "independent_DT_campaign": {
            "binding_offset_from_rounded_article_eV": round(older_mass_gap - older_dt_q, 2),
            "Q_after_later_trap_mass_update_eV_approx": round(dt_q, 3),
            "observed_Q_eV": observed_dt_q, "reported_sigma_eV": 1.0,
            "observed_minus_updated_Q_eV": round(observed_dt_q - dt_q, 3),
            "mass_number_5_endpoint_recoil_eV": recoil_dt,
            "mass_number_6_endpoint_recoil_eV": recoil_t2,
            "T2_minus_DT_kinematic_endpoint_eV": electron_endpoint(q_t2, 6.)-electron_endpoint(dt_q, 5.),
            "paper_DT_to_T2_endpoint_correction_eV": 0.34
        },
        "TRIMS_measured_intact_ion_fractions": {
            "HT": bound["HT"], "sigma_HT": 0.0055, "TT": bound["TT"], "sigma_TT": 0.015,
            "HT_theory_range": [0.55, 0.57], "TT_theory_range": [0.39, 0.57]
        },
        "positive_spectral_counterexample": {
            "levels_eV": levels, "population_A_bound": first, "population_B_bound": second,
            "common_mean_bound_eV": moment(first, 1),
            "common_variance_bound_eV2": moment(first, 2) - moment(first, 1)**2,
            "TT_common_ground_weight": bound["TT"] * first[0],
            "window_eV": window, "window_rate_A_normalized": r1, "window_rate_B_normalized": r2,
            "rate_ratio_A_over_B": r1/r2,
            "common_differential_spectrum_from_eV": max(levels)
        }
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--write", action="store_true")
    opts = parser.parse_args()
    result = run()
    text = json.dumps(result, indent=2) + "\n"
    out = HERE / "independent_results.json"
    if opts.write:
        out.write_text(text, encoding="utf-8")
    elif opts.check:
        assert result == json.loads(out.read_text(encoding="utf-8"))
        print("3089 independent DT recoil, TRIMS branching and moment-matched endpoint check passed")
    else:
        print(text)
