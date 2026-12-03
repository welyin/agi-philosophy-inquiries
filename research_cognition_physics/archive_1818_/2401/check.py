"""Gravity resonance curves, a timed-mirror ambiguity and a force-cancellation holdout."""
import argparse
import hashlib
import importlib.util
import json
from math import pi
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def values():
    cfg = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    old = json.loads((HERE/cfg["reference_constants"]).read_bytes())
    spec = importlib.util.spec_from_file_location("prior_bouncer", HERE/cfg["root_method"])
    prior = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    a = prior.airy_zeros(old)
    hbar = old["planck_J_s"]/(2*pi)
    mass = old["neutron_inertial_mass_kg"]
    force = mass*old["corner_cube_g_m_s2"]
    f13,f14 = cfg["frequency_13_Hz"],cfg["frequency_14_Hz"]
    velocity = cfg["velocity_feature_13_m_s"]
    ratio = f14/f13
    error13,error14 = cfg["frequency_13_printed_width_Hz"],cfg["frequency_14_printed_width_Hz"]
    bounds = [(f14-error14)/(f13+error13), (f14+error14)/(f13-error13)]
    sample_times = np.array([.009,.031,.056])
    weights = np.array([.19,.57,.24])
    grid = np.linspace(0, .006, 175)
    def curve(speed, freq, physical_force, times):
        phases = physical_force*np.outer(speed,times)/(2*pi*freq*hbar)
        return np.sin(phases/2)**2 @ weights
    reference = curve(grid,f13,force,sample_times)
    assert np.max(abs(reference-curve(grid*ratio,f14,force,sample_times)))<2e-14
    scale = 1.37
    assert np.max(abs(reference-curve(grid,f13,force*scale,sample_times/scale)))<2e-14
    # Weak-orbital matrix elements cancel in the ratio of weak-pulse curvatures.
    accel = 2*pi*f13*velocity
    force_null = mass*accel
    for applied in np.linspace(.55,1.45,51)*force_null:
        normalized = (mass*accel-applied)**2/(mass*accel)**2
        assert abs(normalized-(1-applied/force_null)**2) < 1e-13
    r = cfg["prospective_squared_slope_ratio_upper"]**.5
    fractions = {f"1-{j+1}":round(4/(a[j]-a[0])**3,10) for j in range(1,len(a))}
    partial = sum(4/(a[j]-a[0])**3 for j in (2,3))
    pulse_equivalent = pi*hbar*2*pi*f13/(velocity*force)
    free = cfg["free_peak_separate_widths"]
    training = cfg["free_peak_common_width"]
    t13,t14 = free["effective_times_ms"]
    free_f13,free_f14 = free["frequency_Hz"]
    return {"published_ratio_14_over_13":round(ratio,10),
            "same_data_delta_chi2_for_one_more_width":round(training["chi_squared"]-free["chi_squared"],8),
            "ratio_of_effective_times_in_separate_width_model":round(t13/t14,9),
            "feature_14_mm_s_if_separate_times_act_as_monochromatic_dwell":round(velocity*1000*free_f14/free_f13*t13/t14,9),
            "ratio_rectangle_only":list(np.round(bounds,9)),
            "predicted_same_feature_14_mm_s":round(velocity*ratio*1000,8),
            "frequency_only_rectangle_14_mm_s":list(np.round(velocity*1000*np.array(bounds),8)),
            "common_effective_sinusoidal_displacement_um":round(velocity/(2*pi*f13)*1e6,8),
            "timing_equivalent_monovelocity_ms_if_reference_force":round(1000*pulse_equivalent,8),
            "peak_acceleration_m_s2_at_feature_13":round(accel,9),
            "prospective_force_null_N_if_reference_mass":float(f"{force_null:.11g}"),
            "mass_interval_relative_to_measured_force_divided_by_acceleration_if_residual_ratio_bounded":
                [round(1/(1+r),10),round(1/(1-r),10)],
            "ideal_Airy_ground_state_TRK_shares":fractions,
            "two_reported_lines_TRK_share_in_ideal_ground_state":round(partial,9)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    checking = parser.parse_args().check
    result = (json.dumps(values(), indent=2)+"\n").encode()
    path = HERE/"results.json"
    if checking or path.exists():
        assert path.read_bytes()==result
    else:
        with path.open("xb") as file:
            file.write(result)
    print("2401",hashlib.sha256(result).hexdigest()[:12])
