"""Recompute the signed two-port optical/mechanical tests from published numbers."""
import argparse
import itertools
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def ends(reading):
    value, halfwidth = reading
    return value-halfwidth, value+halfwidth


def bessel_factor(x):
    """2 J1(x)/x, power series on the first positive lobe."""
    total = 1.0
    term = 1.0
    for j in range(1,25):
        term *= -(x*x/4)/(j*(j+1))
        total += term
    return total


def row(d, g, gamma):
    squared_split = d*d-4*g*d  # both sides use frequencies divided by 2pi
    growth = (math.sqrt(max(-squared_split, 0))-gamma)/2
    outcome = {"scaled_envelope_growth_kHz":growth, "deterministic_cycle":growth>0}
    if growth > 0:
        rhs = (gamma**2+d**2)/(4*g*d)
        left, right = 0.0, 3.83171
        for _ in range(60):
            middle = (left+right)/2
            if bessel_factor(middle) > rhs:
                left = middle
            else:
                right = middle
        amp = (left+right)/2 * math.hypot(gamma,d)/d
        outcome.update(collective_amplitude_A=amp,phase_rad=2*math.atan2(d,gamma))
    return outcome


def lower_boundary(g, gamma):
    # Stable form even when g is large compared with the positive linewidth.
    return gamma**2/(2*g + math.sqrt(4*g*g-gamma**2))


def inspect(data):
    cfg = data["study_2024"]
    gamma = cfg["gas_width_kHz"][0]
    d_box = ends(cfg["distance_um"])
    phases = [math.pi * value for value in ends(cfg["phase_over_pi"])]
    wavevectors = [2*math.pi*d/cfg["wavelength_um"] for d in d_box]
    assert all(0 < math.sin(kd) and math.cos(kd) < 0 for kd in wavevectors)
    # Each small closed angular interval lies between consecutive cotangent poles.
    rho = max(abs(1/math.tan(kd)/math.tan(phi)) for kd,phi in itertools.product(wavevectors, phases))
    assert rho < 1
    phase_test = {
        "coupling_ratio_abs_gr_over_ga_upper":rho,
        "product_relative_to_ga_squared_upper":rho*rho-1,
        "signed_response_21_over_12_bounds":[-(1+rho)/(1-rho),-(1-rho)/(1+rho)],
    }
    regimes = {}
    for item in cfg["fig2_normalized"]:
        ds = ends(item["delta_over_gamma"])
        gs = ends(item["g_over_gamma"])
        corners = list(itertools.product(ds, gs))
        lower = min(4*g*d-d*d-4*rho*rho*g*g-1 for d,g in corners)
        g_high = gs[1]
        peak_d = min(max(2*g_high,ds[0]),ds[1])
        upper = 4*g_high*peak_d-peak_d**2-1
        regimes[item["name"]] = {
            "growth_margin_over_gamma_squared_at_centre":
                4*item["g_over_gamma"][0]*item["delta_over_gamma"][0]-item["delta_over_gamma"][0]**2-1,
            "margin_bounds_with_gr": [lower,upper],
            "observed": item["observed"],
        }
    assert regimes["high"]["margin_bounds_with_gr"][0] > 0
    assert regimes["middle"]["margin_bounds_with_gr"][1] < 0
    assert regimes["weak"]["margin_bounds_with_gr"][1] < 0

    entries = {item["name"]:item for item in cfg["ed6_rows"]}
    rows = {name:row(item["delta_kHz"],item["g_kHz"],gamma) for name,item in entries.items()}
    a2 = rows["ii"]["collective_amplitude_A"]
    a3 = rows["iii"]["collective_amplitude_A"]
    predicted3 = entries["ii"]["channel1_rice_displacement"] * a3/a2
    measured3 = entries["iii"]["channel1_rice_displacement"]
    iv = entries["iv"]
    lowest_positive_d = lower_boundary(iv["g_kHz"]+iv["g_half_kHz"], ends(cfg["gas_width_kHz"])[0])
    minimum_omitted_excursion = lowest_positive_d-(iv["delta_kHz"]+iv["delta_half_kHz"])
    figure3_g = cfg["fig3_fixed_g_over_gamma"][0]

    earlier = data["study_2022"]
    phase0,phasepi = earlier["signed_breathing_minus_com_kHz_approx"]
    bare = earlier["reference_frequency_kHz_approx"]
    exact_frequency_difference = math.sqrt(2*bare**2-(bare+phase0)**2)-bare
    # Independent proposed reciprocal-drive quadrature, intentionally a stable work point.
    pulse_ms = .25
    g = cfg["fig2_normalized"][1]["g_over_gamma"][0]*gamma
    transferred = math.exp(-math.pi*gamma*pulse_ms)*math.sinh(2*math.pi*g*pulse_ms)
    return {
        "2022_phase_flip":{
            "positive_calibration_kHz":phase0, "first_order_prediction_kHz":-phase0,
            "held_out_reported_kHz_approx":phasepi, "unchanged_coupling_rival_kHz":phase0,
            "rival_minus_observed_kHz_approx":phase0-phasepi,
            "exact_fixed_bare_equal_mass_squared_stiffness_prediction_kHz":exact_frequency_difference,
        },
        "2024_signed_optical_ports":phase_test,
        "2024_fig2_without_cycle_fit":regimes,
        "fig3_same_polarization_central_hopf_interval_delta_over_gamma":[lower_boundary(figure3_g,1),
            4*figure3_g-lower_boundary(figure3_g,1)],
        "ed6_stationary_predictions":rows,
        "ed6_ii_trains_one_channel_gain_iii_holds_out":{
            "predicted_channel1_Rice_displacement_iii":predicted3,
            "measured_channel1_Rice_displacement_iii":measured3,
            "predicted_ratio":a3/a2,"observed_ratio":measured3/entries["ii"]["channel1_rice_displacement"],
            "observed_minus_prediction":measured3-predicted3,
            "conditional_gain_iii_over_gain_ii_needed":measured3/predicted3,
        },
        "ed6_iv_specific_failure":{
            "most_favourable_lower_hopf_detuning_kHz":lowest_positive_d,
            "extra_positive_detuning_beyond_reported_upper_corner_to_reach_instability_kHz":minimum_omitted_excursion,
            "observed_displaced_component_weight":iv["fitted_mixture_weights"][1],
        },
        "proposed_unperformed_signed_impulse":{
            "gas_width_kHz":gamma,"g_a_kHz":g,"detuning_kHz":2*g,"time_ms":pulse_ms,
            "quadrature_input1_output2_imag":-transferred, "quadrature_input2_output1_imag":transferred,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write",action="store_true")
    action.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = inspect(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    # Round output only, removing sub-ulp platform libm variability.
    def normalize(obj):
        if isinstance(obj,float):
            return round(obj,12)
        if isinstance(obj,dict):
            return {k:normalize(v) for k,v in obj.items()}
        if isinstance(obj,list):
            return [normalize(v) for v in obj]
        return obj
    result = normalize(result)
    path = HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    elif result != json.loads(path.read_text(encoding="utf-8")):
        raise SystemExit("3033 disk mismatch")
    print("3033 passed")


if __name__=="__main__":
    main()
