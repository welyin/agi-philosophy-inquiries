"""Transfer one measured pion two-photon width and one independently measured slope."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def run():
    p = json.loads((HERE / "inputs.json").read_bytes())
    m0, mc, mk = p["m_pi0_GeV"], p["m_pi_plus_GeV"], p["m_K_loop_GeV"]
    e2 = 4*math.pi/p["alpha_inverse"]
    width, stat, syst = p["primex_gamma_gamma_eV"]
    relative_width = math.hypot(stat, syst)/width
    e = math.sqrt(e2)
    g = math.sqrt(64 * math.pi * width * 1e-9 / m0**3)
    common = p["leading_anomaly_level"]/(4*math.pi**2)
    f = e2*common / g
    stripped = common/f**3
    fv = mc*g/(math.sqrt(2)*e2)
    assert math.isclose(stripped, (g/e2)**3 / common**2)
    three_variants = {}
    for enhancement in p["examples_width_enhancement"]:
        f_variant = f*math.sqrt(1+enhancement)
        three_variants[str(enhancement)] = common / f_variant**3

    vud, vud_err = p["nuclear_Vud"]
    rad, rad_err = p["delta_pi_inclusive_GRS"]
    mu = p["m_mu_GeV"]
    weak_width = p["G_F_GeV_minus2"]**2 * vud**2 * 2*f**2 * mc * mu**2 * (1-(mu/mc)**2)**2 * (1+rad)/(8*math.pi)
    tau = 1e9*p["hbar_GeV_s"]*p["branch_pi_mu2gamma"]/weak_width
    tau_unc = tau*math.hypot(relative_width, 2*vud_err/vud, rad_err/(1+rad))
    # Uncertainty entries here propagate the input widths only. They omit higher-order matching.
    pred = {}
    for name, value, uncertainty, measurement in (
        ("timelike_stripped", stripped, 1.5*relative_width*stripped, p["timelike_three_pions_stripped_GeV_minus3"]),
        ("real_photon_with_e", e*stripped, 1.5*relative_width*e*stripped, p["compass_preliminary_with_e_GeV_minus3"]),
        ("charged_FV", fv, relative_width*fv/2, p["pibeta_unconstrained_FV"]),
        ("charged_tau_ns", tau, tau_unc, p["triumf_tau_ns"])):
        diff = measurement[0] - value
        pred[name] = {"predicted": value, "input_width": uncertainty, "measured": measurement[0],
                      "measured_minus_pred": diff, "difference_over_input_widths": diff/math.hypot(uncertainty, *measurement[1:])}

    # ChPT difference: both dimensionless slopes share a C22^W term after division by m_pi^2.
    fac = mc**2/m0**2
    correction = mc**2/(96*math.pi**2*f**2)*math.log(mk**2/mc**2)
    neutral, neutral_u = p["NA62_dalitz_slope"]
    slope = neutral*fac + correction
    unc = math.hypot(neutral_u*fac, correction*relative_width)
    # Verify scale and counterterm cancellation by solving the two formulae at separate scales.
    for scale in (0.6, 0.775, 1.0):
        log0 = -(2+math.log(mc**2*mk**2/scale**4))/(96*math.pi**2*f**2)
        common_counterterm = neutral/m0**2 - log0
        logc = -(1+math.log(mc**2/scale**2))/(48*math.pi**2*f**2)
        assert math.isclose((common_counterterm + logc)*mc**2, slope, abs_tol=2e-14)
    measured, meas_u = p["pibeta_unconstrained_slope"]
    return {"round": p["round"], "two_photon_g_GeV_minus1": g, "inferred_F_GeV": f,
            "u_F_from_width_GeV": f*relative_width/2, "independent_material_comparisons": pred,
            "three_pion_stripped_if_physical_neutral_width_enhanced": three_variants,
            "charged_signed_slope": {"neutral_slope_rescaled_only": neutral*fac, "chiral_log_shift": correction,
                "predicted": slope, "input_width": unc, "unconstrained_PIBETA": measured,
                "measured_minus_prediction": measured-slope,
                "difference_over_input_widths": (measured-slope)/math.hypot(unc, meas_u),
                "neutral_u_needed_for_two_widths_if_charged_exact": correction/(2*fac),
                "equal_slope_u_needed_for_two_widths": correction/(2*math.sqrt(1+fac**2)),
                "FV_at_half_scaled_q2_over_FV0_linear": 1+slope/2},
            "leading_massfreedom": {"quark_mass_sum_multiple": 1.05,
                "neutral_pion_mass_multiple": math.sqrt(1.05), "width_multiple_at_fixed_F": 1.05**1.5}}


def rounded(data):
    if isinstance(data, dict):
        return {k: rounded(v) for k, v in data.items()}
    return round(data, 10)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    output = rounded(run())
    dest = HERE / "results.json"
    if args.check:
        assert json.loads(dest.read_bytes()) == output
        print("3186 checked")
    else:
        dest.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
