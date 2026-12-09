"""Check which measurement port and transfer function the inferred force belongs to."""
import argparse
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def compute(d):
    f, m = d["f_Hz"], d["m_kg"]
    omega = 2*math.pi*f
    stiffness = m*omega**2
    gamma = 2/d["tau_amplitude_s_lower"]
    linewidth = gamma/(2*math.pi)
    h, kb = d["h_J_s"], d["kB_J_K"]
    zpf = math.sqrt(h/(4*math.pi*m*omega))
    flux_unit = h/(2*d["e_C"])
    mutual = flux_unit/d["inverse_mutual_A_per_Phi0"]
    total = sum(d[k] for k in ("pickup_L_H","twisted_pair_L_H","input_L_H","calibration_L_H"))
    flux_zpf = d["pickup_zero_point_in_Phi0"]*mutual/total
    voltage_zpf = d["SQUID_gain_V_per_Phi0"]*flux_zpf
    checked_gain = voltage_zpf/zpf*1e-6
    asd = d["one_sided_observed_force_ASD_N_rtHz"]
    fdt_T = asd**2/(4*kb*m*gamma)
    half_width = linewidth/2
    W = d["bandwidth_Hz"]/2
    capture = 2/math.pi*math.atan(W/half_width)
    mode_T = d["effective_mode_K"]
    core = half_width*math.tan(math.atan(W/half_width)-math.pi/2*mode_T/fdt_T)

    def exact_lorentz_fraction(inner, outer):
        # Integrate both sides of resonance with x=delta_f=(linewidth/2)tan(theta).
        # The Jacobian removes the narrow peak before composite Simpson quadrature.
        lo, hi = math.atan(inner/half_width), math.atan(outer/half_width)
        cells = 4096
        step = (hi-lo)/cells
        integral = 0.
        for j in range(cells+1):
            theta = lo+j*step
            detuning = 2*math.pi*half_width*math.tan(theta)
            jacobian = half_width/math.cos(theta)**2
            density = 0.
            for dw in (detuning, -detuning):
                den = (dw*(2*omega+dw))**2+(gamma*(omega+dw))**2
                density += 4*gamma*omega**2/den
            factor = 1 if j in (0,cells) else (4 if j%2 else 2)
            integral += factor*jacobian*density
        return integral*step/3

    capture_exact = exact_lorentz_fraction(0.,W)
    core_frac_exact = exact_lorentz_fraction(core,W)
    measured = d["representative_detected_force_N"]
    scale = d["global_scale"]
    particle = measured/scale
    cancelled = particle-measured
    platform = cancelled/(m*omega**2)
    f_susp = f/d["author_frequency_ratio_approx"]

    def support_accelerance(test_f):
        return 1/(1-(f_susp/test_f)**2)

    h0 = support_accelerance(f)
    beta = (1-scale)/h0

    def prediction(test_f):
        response = support_accelerance(test_f)
        scale_at_f = 1-beta*response
        net_force = particle*scale_at_f
        den = math.hypot(stiffness-m*(2*math.pi*test_f)**2, m*gamma*2*math.pi*test_f)
        return {"f_Hz": test_f, "support_accelerance": response,
                "normalized_scale": scale_at_f, "force_aN": net_force*1e18,
                "difference_from_constant_scale_aN": (net_force-measured)*1e18,
                "absolute_relative_position_fm": net_force/den*1e15,
                "position_difference_from_constant_scale_fm": (net_force-measured)/den*1e15}

    assert abs(checked_gain/d["reported_voltage_gain_V_per_um"]-1)<d["reported_gain_fractional_uncertainty"]
    assert abs((2/math.pi)*(math.atan(W/half_width)-math.atan(core/half_width))*fdt_T-mode_T)<1e-7
    assert abs(capture_exact-capture)<1e-7 and abs(core_frac_exact*fdt_T-mode_T)<1e-6
    return {"magnetic_readout": {"k_N_m":stiffness, "x_zpf_fm":zpf*1e15,
            "L_total_nH":total*1e9, "M_input_nH":mutual*1e9, "pickup_over_SQUID_flux":total/mutual,
            "actual_SQUID_zero_point_nPhi0":flux_zpf*1e9, "actual_zero_point_nV":voltage_zpf*1e9,
            "inferred_gain_V_per_um":checked_gain, "relative_difference_vs_reported":checked_gain/d["reported_voltage_gain_V_per_um"]-1},
        "stationary_white_noise_test": {"linewidth_uHz_at_reported_tau":linewidth*1e6,
            "rms_displacement_at_3K_pm":math.sqrt(kb*mode_T/stiffness)*1e12,
            "bath_and_3K_white_F_ASD_aN_rtHz":[math.sqrt(4*kb*m*gamma*T)*1e18 for T in (d["bath_K"],mode_T)],
            "nominal_equivalent_T_of_0_5fN_K":fdt_T,
            "high_Q_capture_fraction_in_plusminus4mHz":capture,
            "exact_band_fraction_in_full_susceptibility":capture_exact,
            "exact_T_from_exterior_of_proposed_core_K":core_frac_exact*fdt_T,
            "minimum_core_exclusion_halfwidth_mHz_at_nominal_tau":core*1000,
            "asymptotic_relative_linewidth_over_frequency":linewidth/f},
        "two_body_identifiability": {"representative_nominal_particle_force_aN":particle*1e18,
            "unmeasured_support_cancellation_aN_if_full_particle_response":cancelled*1e18,
            "support_acceleration_m_s2":cancelled/m, "support_amplitude_fm":platform*1e15,
            "exterior_relative_meter_required_for_0_02_fm":particle*d["scale_SE"]/(m*omega**2)*1e15,
            "equivalent_support_force_noise_displacement_fm_rtHz":asd/stiffness*1e15,
            "uncorrected_voltage_gain_7pct_in_scale_units":scale*d["reported_gain_fractional_uncertainty"],
            "assumed_support_pole_Hz":f_susp, "support_source_field_to_particle_ratio":beta,
            "scale_if_both_experience_identical_field":1-h0,
            "small_detuning_prediction":prediction(f+d["typical_force_drive_detune_Hz"]),
            "half_frequency_unmeasured_prediction":prediction(f*d["test_frequency_fraction"])}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    results = compute(inputs)
    path = HERE/"independent_results.json"
    if args.check:
        assert results == json.loads(path.read_text(encoding="utf-8"))
        print("3750 independent OK")
    else:
        path.write_text(json.dumps(results,indent=2)+"\n", encoding="utf-8")
