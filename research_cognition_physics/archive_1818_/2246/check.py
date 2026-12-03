"""Replay printed ECCS results, energy observability, and a signed-charge test."""
import argparse
from fractions import Fraction as F
import hashlib
import json
from math import hypot
from pathlib import Path


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())


def recorded_results():
    early, nist = CFG["ptb_early"], CFG["nist"]
    n = early["ramp_electron_commands"]
    e = early["e_historical_C"]
    cap = early["bridge_pF"] * 1e-12
    span = n * e / cap
    amp = span / 2
    stored = cap * amp**2 / 2
    scale = early["K_J90_GHz_per_V90"] / early["K_J_historical_GHz_per_V"]
    assert round(hypot(early["common_type_B_ppm"], early["four_run_scatter_of_mean_ppm"]), 2) == 1.66
    assert abs(span - n*early["Q_S_rounded_C"]/cap) < span*early["total_standard_uncertainty_ppm"]*1e-6
    rc = early["estimated_leakage_resistance_lower_ohm"]
    return {
        "nominal_ramp_charge_pC": n*e*1e12,
        "nominal_full_ramp_seconds": n/early["ramp_transfer_frequency_Hz"],
        "predicted_full_voltage_span_SI_V": span,
        "predicted_full_span_in_historical_V90": span/scale,
        "span_from_published_QS_and_rounded_bridge_equivalent_SI_V": n*early["Q_S_rounded_C"]/cap,
        "span_difference_using_published_relative_result_uV": span*early["published_Q_S_over_e_minus_one_ppm"],
        "comparison_standard_uncertainty_uV": span*early["total_standard_uncertainty_ppm"],
        "centered_linear_one_plateau_energy_pJ": stored*1e12,
        "two_one_sided_endpoint_Riemann_errors_combined_upper_aJ": 2*e*amp*1e18,
        "single_electron_linear_charging_offset_eV": e/(2*cap),
        "span_as_charge_from_zero_overestimate_factor": ((n*e)**2/(2*cap))/stored,
        "shuttle_relative_error_counted": early["shuttle_observed_errors"]/(
            early["shuttle_gate_seconds"] * early["ramp_transfer_frequency_Hz"]),
        "pre_ramp_RTE_times_N_electrons": early["shuttle_relative_error_before_figure8_ramp"]*n,
        "conditional_ohmic_leak_charge_over_15s_electrons": amp*early["hold_seconds"]/(rc*e),
        "conditional_ohmic_energy_loss_over_15s_upper_aJ": amp**2*early["hold_seconds"]*1e18/rc,
        "between_campaign_central_relative_product_difference_ppm":
            early["published_Q_S_over_e_minus_one_ppm"]-nist["C0_over_CECCS_minus_one_ppm"],
        "between_campaign_sigma_if_uncorrelated_ppm": hypot(nist["standard_uncertainty_ppm"],
                                                            early["total_standard_uncertainty_ppm"]),
        "between_campaign_sigma_upper_without_covariance_ppm":
            early["total_standard_uncertainty_ppm"]+nist["standard_uncertainty_ppm"],
    }


def shape(x):
    return x**2*(1-x**2)**2 if abs(x) <= 1 else 0


def signed_energy_test(experiment):
    params = CFG["prospective"]
    lam = F(params["smooth_nonlinearity"])
    t = F(params["sample_fraction_of_voltage"])
    # For |x| <= 1, |2x(1-x^2)(1-3x^2)| <= 4.
    assert 4*abs(lam) < 1
    integral = F(1,3)-F(2,5)+F(1,7)
    n = CFG["ptb_early"]["ramp_electron_commands"]
    base = experiment["centered_linear_one_plateau_energy_pJ"]
    positive, negative = 1-2*lam*integral, 1+2*lam*integral
    # Independent Stieltjes calculation of work on each sign of the actual curve.
    for sign, expected in [(1, positive), (-1, negative)]:
        coefs = [(1,F(1)), (2,lam), (4,-2*lam), (6,lam)]
        work = sum(F(degree,degree+1)*coef*sign**(degree+1) for degree,coef in coefs)
        assert 2*work == expected
    for k in range(25):
        v = F(k,12)
        q_plus = v + lam*shape(v)
        q_minus = -v + lam*shape(-v)
        assert q_plus-q_minus == 2*v
    assert shape(0) == shape(1) == 0
    excess_count = lam*n*shape(t)
    mesh_checks = []
    for segments in params["signed_mesh_segments"]:
        step = F(1,segments)
        # A piecewise linear tent on each unmeasured interval saturates the bound.
        knot_samples = [(i % 2) * step/2 for i in range(2*segments+1)]
        area = sum((x+y)*step/4 for x,y in zip(knot_samples,knot_samples[1:]))
        assert 4*area == F(1,segments)
        mesh_checks.append({"segments": segments, "sharp_worst_halfwidth_pJ": base/segments})
    return {
        "dimensionless_bump_integral_on_0_to_1": str(integral),
        "min_dq_dv_in_units_C_conservative": float(1-4*abs(lam)),
        "positive_plateau_pJ": base*float(positive),
        "negative_plateau_pJ": base*float(negative),
        "positive_minus_negative_aJ": base*1e6*float(positive-negative),
        "signed_half_voltage_excess_electron_units": float(excess_count),
        "excess_charge_aC": float(excess_count)*CFG["ptb_early"]["e_historical_C"]*1e18,
        "sharp_abs_asymmetry_over_linear_one_plateau_energy": 1,
        "signed_mesh_checks": mesh_checks,
    }


def run():
    values = recorded_results()
    return {"round":2246, "meters":values, "countermodel_and_holdout":signed_energy_test(values)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    path = HERE / "results.json"
    payload = (json.dumps(run(), indent=2) + "\n").encode()
    if parser.parse_args().check:
        if path.read_bytes() != payload:
            raise SystemExit("2246 numerical record differs")
    else:
        path.write_bytes(payload)
    print("2246 ECCS verified", hashlib.sha256(payload).hexdigest()[:12])
