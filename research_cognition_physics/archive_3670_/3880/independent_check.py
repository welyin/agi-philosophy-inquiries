"""Phase harmonics of two qBounce ladders with a mechanical Ramsey drive."""

import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def path_amplitudes(freq, links, velocity, apparatus, include_upper):
    nu1, nu2 = links
    force = apparatus["neutron_mass_kg"] * apparatus["gravity_m_per_s2"]
    coupling_scale = apparatus["mirror_speed_amplitude_m_per_s"] * force / apparatus["Planck_J_s"]
    detuning = 2*np.pi * np.array([0, nu1-freq, nu1+nu2-2*freq])
    H = np.diag(detuning)
    H[1,0] = H[0,1] = coupling_scale / (2*nu1)
    H[2,1] = H[1,2] = coupling_scale / (2*nu2) if include_upper else 0
    eigenvalues, U = np.linalg.eigh(H)
    tau = apparatus["pulse_region_m"] / velocity
    free_time = apparatus["free_region_m"] / velocity
    pulse = (U * np.exp(-1j*eigenvalues*tau)) @ U.T
    assert np.max(np.abs(pulse.conj().T @ pulse - np.eye(3))) < 1e-13
    return pulse[0,:] * np.exp(-1j*detuning*free_time) * pulse[:,0]


def coefficients(paths):
    return np.array([np.vdot(paths[:len(paths)-k], paths[k:]) for k in range(len(paths))])


def evaluate_grid(freq, speeds, p, allow_upper):
    c = np.zeros(3, dtype=complex)
    c[0] = p["detector_background_mcount_per_s"]
    for branch, weight in zip(p["branches_Hz"], p["table_4_1_relative_rate_scales_mcount_per_s"]):
        for speed in speeds:
            paths = path_amplitudes(freq, branch, speed, p, allow_upper)
            c += weight * coefficients(paths) / len(speeds)
            probe = 0.37
            analytic = coefficients(paths)
            rate = analytic[0].real + 2 * np.real(analytic[1]*np.exp(1j*probe)
                                                   + analytic[2]*np.exp(2j*probe))
            independent = abs(np.sum(paths*np.exp(1j*probe*np.arange(3))))**2
            assert abs(rate-independent) < 1e-12
    return c


def rate_at(c, angle):
    return c[0].real + 2*np.real(c[1]*np.exp(1j*angle)+c[2]*np.exp(2j*angle))


def full_two_state_contrast(freq, v, phase_origin, p, resolution):
    """Midpoint SU(2) pulses, retaining the counter-rotating sinusoid."""
    phases = (phase_origin + np.pi*np.arange(4)/2)[:,None]
    entry = 2*np.pi*np.arange(16)[None,:]/16
    omega = 2*np.pi*freq
    tau = p["pulse_region_m"]/v
    free = p["free_region_m"]/v
    steps = math.ceil(resolution*tau*freq)
    dt = tau/steps
    rates = np.full(4, p["detector_background_mcount_per_s"])
    for branch, weight in zip(p["branches_Hz"], p["table_4_1_relative_rate_scales_mcount_per_s"]):
        primary = branch[0]
        gap = 2*np.pi*(primary-freq)
        Omega = (p["mirror_speed_amplitude_m_per_s"]*p["neutron_mass_kg"]
                 *p["gravity_m_per_s2"]/(p["Planck_J_s"]*primary))
        lower = np.ones((4,entry.size), dtype=complex)
        upper = np.zeros_like(lower)
        for start, phi in [(0,0), (tau+free,phases)]:
            for i in range(steps):
                t = start + (i+0.5)*dt
                h = Omega/2 * (np.exp(-1j*phi) + np.exp(1j*(2*omega*t+2*entry+phi)))
                norm = np.sqrt((gap/2)**2 + abs(h)**2)
                sinc = dt*np.sinc(norm*dt/np.pi)
                cos = np.cos(norm*dt)
                lower, upper = ((cos+1j*sinc*gap/2)*lower - 1j*sinc*np.conj(h)*upper,
                                -1j*sinc*h*lower + (cos-1j*sinc*gap/2)*upper)
            if start == 0:
                upper *= np.exp(-1j*gap*free)
        assert np.max(abs(abs(lower)**2+abs(upper)**2-1)) < 2e-11
        rates += weight*(abs(lower)**2).mean(axis=1)
    return float(np.dot([1,-1,1,-1],rates)/4)


def contrast(c, plan):
    phases = np.pi*np.arange(4)/2
    angle = -np.angle(c[2])/2
    phase_table = [float(rate_at(c, phi)) for phi in phases]
    optimal = np.array([rate_at(c, angle+phi) for phi in phases])
    D = np.dot([1,-1,1,-1], optimal) / 4
    assert math.isclose(D, 2*abs(c[2]), abs_tol=1e-12)
    mean = float(c[0].real)
    phase_rad = math.radians(plan["phase_error_deg_example"])
    false_bound = 4*abs(c[1])*math.sin(phase_rad/2)
    return {
        "return_rates_at_0_90_180_270_mcount_per_s": phase_table,
        "ordinary_unrotated_four_phase_contrast_mcount_per_s": float(2*c[2].real),
        "design_phase_origin_deg": float(math.degrees(angle)),
        "rotated_four_phase_contrast_mcount_per_s": float(D),
        "mean_rate_mcount_per_s": mean,
        "cos1_sin1_only_two_endpoint_surrogate_mean_amplitude": [
            (phase_table[0]+phase_table[2])/2, (phase_table[0]-phase_table[2])/2],
        "false_four_phase_contrast_at_phase_error_example_same_first_harmonic_mcount_per_s":
            float(false_bound),
        "ideal_3sigma_count_time_days_at_input_rates": float(
            plan["z_planning"]**2 * mean * 1000 / D**2 / 86400)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))
    p, plan = inputs["apparatus_or_table_inputs"], inputs["design"]
    v0 = p["nominal_beam_speed_m_per_s"]
    edge, size = plan["half_width_example_speed_bin_m_per_s"], plan["number_uniform_midpoints"]
    speeds = v0 + edge*(2*(np.arange(size)+0.5)/size-1)
    out = []
    for freq in plan["drive_frequencies_Hz"]:
        one = evaluate_grid(freq, [v0], p, True)
        spread = evaluate_grid(freq, speeds, p, True)
        simple = evaluate_grid(freq, speeds, p, False)
        assert abs(simple[2]) < 1e-14
        phase_origin = -np.angle(spread[2])/2
        coarse = full_two_state_contrast(freq, v0, phase_origin, p, 24)
        fine = full_two_state_contrast(freq, v0, phase_origin, p, 48)
        assert abs(coarse - fine) < 2e-5
        out.append({"drive_Hz": freq, "mono_velocity": contrast(one, plan),
                    "uniform_design_bin": contrast(spread, plan),
                    "independent_two_state_second_harmonic_mcount_per_s": float(abs(simple[2])),
                    "full_sine_two_level_four_phase_contrast_at_mean_velocity_mcount_per_s": fine,
                    "time_step_doubling_absolute_change_mcount_per_s": abs(coarse-fine)})
    # Round below physically relevant precision so LAPACK installations compare.
    def rounded(obj):
        if isinstance(obj, dict):
            return {k: rounded(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [rounded(v) for v in obj]
        return round(obj,9) if isinstance(obj, float) else obj
    result = rounded(out)
    saved = HERE / "independent_results.json"
    if args.check:
        assert result == json.loads(saved.read_text(encoding="utf-8"))
        print("3880 independent phase-harmonic checks passed")
    else:
        saved.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
