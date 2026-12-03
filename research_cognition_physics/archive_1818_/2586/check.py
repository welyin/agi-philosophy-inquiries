"""Audit the paid heat Fourier moment and the same-contact waveform comparison."""
import argparse
import cmath
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def harmonic(values, roots):
    return sum(a*z for a, z in zip(values, roots))/len(values)


def normalized(obj):
    if isinstance(obj, dict):
        return {k: normalized(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [normalized(v) for v in obj]
    if isinstance(obj, float):
        value = round(obj, 12)
        return 0.0 if value == 0 else value
    return obj


def calculate():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    experiment, design = data["paper"], data["proposed"]
    freq = experiment["second_sound_Hz"]
    quality = experiment["quality_factor_approx"]
    power_peak = (experiment["sine_voltage_V_pp"]/2)**2 / experiment["bottom_resistance_approx_ohm"]
    sample_time = design["integer_heat_periods"]/freq
    mean_power = power_peak/2
    d = design["duty"]
    ideal_gate = power_peak*math.sin(math.pi*d)/math.pi
    ideal_sine = power_peak/4
    n = design["phase_bins"]
    phases = [2*math.pi*(j+0.5)/n for j in range(n)]
    roots = [cmath.exp(-1j*phi) for phi in phases]
    sine = [mean_power*(1+math.cos(phi)) for phi in phases]
    gate = [power_peak if math.cos(phi) > 0 else 0 for phi in phases]
    s = harmonic(sine, roots)
    g = harmonic(gate, roots)
    assert abs(sum(gate)/n - mean_power) < 1e-12
    assert abs(sum(sine)/n - mean_power) < 1e-12
    assert abs(s-ideal_sine) < 1e-12 and abs(g-ideal_gate) < 1e-9
    # Direct constrained rearrangement for multiple duty cycles and orientations.
    bound_errors = []
    for frac in [0.125, 0.25, 0.5, 0.75]:
        for angle in [0.0, 0.373]:
            ranked = sorted((math.cos(phi-angle) for phi in phases), reverse=True)
            attained = power_peak*sum(ranked[:round(n*frac)])/n
            bound_errors.append(abs(attained-power_peak*math.sin(math.pi*frac)/math.pi))
    assert max(bound_errors) < 1e-9
    transfer = (0.7+0.1j) * cmath.exp(-2j*math.pi*freq*design["additional_delay_s"])
    assert abs((transfer*g)/(transfer*s) - 4/math.pi) < 1e-6
    tau = quality/(math.pi*freq)
    cross_t = tau*math.log(2)
    assert abs(-1 + 2*math.exp(-cross_t/tau)) < 1e-12
    radius = experiment["tube_inner_diameter_m"]/2
    return normalized({
        "reported_setting_derived_not_independent_calorimetry": {
            "voltage_drive_Hz_for_selected_resonance": freq/2,
            "peak_bottom_dissipation_W": power_peak,
            "mean_bottom_dissipation_W": mean_power,
            "mean_bottom_power_per_cross_section_mW_cm2": mean_power*1e3/(math.pi*(100*radius)**2),
            "source_equation_7_geometric_factor": (1e3*radius)**2/(4*experiment["tube_length_m"]*1e3*experiment["centre_filament_radius_mm"]),
            "central_max_electrical_surface_flux_W_cm2": 1e-3*experiment["centre_filament_power_max_mW"]/experiment["centre_surface_cm2"]
        },
        "new_equal_joule_test": {
            "duration_s": sample_time, "each_symbol_bottom_energy_mJ": 1000*sample_time*mean_power,
            "sine_complex_harmonic_mW": 1e3*ideal_sine,
            "optimal_gate_complex_harmonic_mW": 1e3*ideal_gate,
            "predicted_full_record_ratio": ideal_gate/ideal_sine,
            "largest_discrete_bound_error_W": max(bound_errors),
            "example_discrete_full_record_gain_ratio": abs((transfer*g)/(transfer*s))
        },
        "single_pole_only": {
            "power_linewidth_Hz": freq/quality, "amplitude_ring_time_s": tau,
            "phase_flip_zero_cross_s": cross_t,
            "fraction_forgetting_previous_signed_steady_amplitude_at_20_periods": 1-math.exp(-sample_time/tau)
        },
        "allpass_example": {
            "extra_time_s": design["additional_delay_s"],
            "same_resonance_magnitude_factor": abs(cmath.exp(-2j*math.pi*freq*design["additional_delay_s"]))
        }
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = (json.dumps(calculate(), ensure_ascii=False, indent=2)+"\n").encode("utf-8")
    destination = HERE / "results.json"
    if args.check:
        if not destination.exists() or destination.read_bytes() != out:
            raise SystemExit("stored results differ")
    else:
        destination.write_bytes(out)
    print(hashlib.sha256(out).hexdigest()[:12])
