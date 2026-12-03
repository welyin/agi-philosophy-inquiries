"""Remote E3 redshift budget and E2 spatial solar-template prediction."""
import argparse
import hashlib
import json
from fractions import Fraction as Q
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent


def calculate():
    # Tofful et al., Table I and Eq. 1. Frequency shifts in parts in 10^18.
    npl_static, npl_dynamic = Q("1186.9"), Q("8.7")
    ptb_static, ptb_dynamic = Q("8487.4"), Q("9.4")
    g = (ptb_static + ptb_dynamic) - (npl_static + npl_dynamic)
    residual, total_width, geo_width = Q("1.0"), Q("4.8"), Q("3.5")
    other_widths = list(map(Q, ["2.8", "0.4", "0.9", "1.6"]))
    corners = []
    for signs in product((-1, 1), repeat=len(other_widths) + 1):
        d_geo = signs[0] * geo_width
        noise = sum(s*w for s, w in zip(signs[1:], other_widths))
        corners.append((residual - noise - d_geo)/(g + d_geo))

    # Same source, a stationary isotropic linear response and matched templates.
    # Use magnitudes for cross-publication results: a Fourier phase convention
    # cannot alter these bounds. The two site comparisons are not simultaneous.
    solar_lever = Q("5.0e-14")
    yearly_difference, yearly_width = Q("-9.7e-8"), Q("7.7e-8")
    daily_e3, daily_e3_width = Q("-2.4e-5"), Q("2.0e-5")
    predicted_difference = solar_lever*abs(yearly_difference)
    projected_width = solar_lever*yearly_width
    c = Q(299792458)
    spatial_effect_if_coefficient_one = g * Q("1e-18")
    return {
        "redshift_PTB_minus_NPL_e_minus_18": {
            "static": ptb_static - npl_static, "sampled_dynamic": ptb_dynamic - npl_dynamic,
            "combined": g, "unredshifted_after_other_corrections": g + residual,
            "reported_corrected_residual": residual, "reported_total_width": total_width
        },
        "effective_geopotential_difference_m2_s2": spatial_effect_if_coefficient_one*c*c,
        "effective_redshift_scaling_anomaly": {
            "central": residual/g, "linearized_reported_width": total_width/g,
            "componentwise_one_width_box_no_covariance_claim": [min(corners), max(corners)]
        },
        "solar_day_peak": {
            "E3_measured_template_amplitude": daily_e3*solar_lever,
            "E3_reported_template_width": daily_e3_width*solar_lever,
            "E3_E2_predicted_difference_magnitude_at_central_coefficients": predicted_difference,
            "predicted_difference_abs_max_one_width": predicted_difference+projected_width,
            "predicted_difference_abs_max_two_widths": predicted_difference+2*projected_width,
            "predicted_difference_to_E3_measured_width": predicted_difference/(daily_e3_width*solar_lever)
        }
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    data = calculate()
    assert data["redshift_PTB_minus_NPL_e_minus_18"]["combined"] == Q("7301.2")
    assert data["solar_day_peak"]["predicted_difference_abs_max_one_width"] == Q("8.7e-21")
    payload = json.dumps(data, default=float, ensure_ascii=False, indent=2) + "\n"
    path = HERE/"independent_results.json"
    if parser.parse_args().check:
        if path.read_text(encoding="utf-8") != payload:
            raise SystemExit("stored results differ")
    else:
        path.write_text(payload, encoding="utf-8")
    print("1992 independent", hashlib.sha256(payload.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
