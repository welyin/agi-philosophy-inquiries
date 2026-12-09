"""Fixed-number response of three acoustic cells and conditional external field."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def nonlinear_outer(params, outer_quanta, center_quanta, steps):
    """Outer cell's excess particle count at half a Josephson period (mean field)."""
    u, link, freq, atoms, recoil = params
    def slope(x, phase):
        def weight(number):
            return math.sqrt(recoil / (recoil + 2 * u * number))
        return (-link / freq * math.sin(phase),
                u / freq * (3*x + outer_quanta*weight(atoms+x) - center_quanta*weight(atoms-2*x)))
    dt = math.pi / steps
    x, phase = 0., 0.
    phase_max = 0.
    for _ in range(steps):
        a, b = slope(x, phase)
        c, d = slope(x + dt*a/2, phase + dt*b/2)
        e, f = slope(x + dt*c/2, phase + dt*d/2)
        g, j = slope(x + dt*e, phase + dt*f)
        x += dt*(a+2*c+2*e+g)/6
        phase += dt*(b+2*d+2*f+j)/6
        phase_max = max(phase_max, abs(phase))
    return x, phase_max

def run():
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    const = json.loads((HERE/data["reuse"]).read_text(encoding="utf8"))["constants"]
    h, mass = const["h_Js"], const["mass_Rb87_kg"]
    atoms, mu = data["atom_number_per_cell"], data["chemical_potential_over_h_Hz"]
    load, freq = data["total_mode_quanta"], data["ordinary_symmetric_exchange_frequency_Hz"]
    k = data["mode_wavenumber_per_um"]*1e6
    recoil = h*k*k / (8*math.pi**2*mass)
    energy = math.sqrt(recoil*(recoil+2*mu))
    alpha = recoil / energy
    u = mu / atoms
    link = freq**2/(3*u)
    params = (u, link, freq, atoms, recoil)
    def both_runs(steps):
        cent, pc = nonlinear_outer(params, 0, load, steps)
        edge, pe = nonlinear_outer(params, load/2, 0, steps)
        return (2*(cent-edge), max(pc, pe))
    coarse, _ = both_runs(256)
    deficit, peak_phase = both_runs(512)
    assert abs(deficit-coarse) < 1e-4
    timing = 1 + math.cos(2*math.pi*freq*data["window_halfwidth_ms"]/1000)
    minimum = timing*load*alpha*(1-data["relative_coefficient_allowance"])
    minimum -= 2*data["count_bias_allowance_per_preparation_atoms"]
    d = data["cell_separation_um"] * 1e-6
    empty_span = d - 2*data["cell_radius_um"]*1e-6
    bulk_speed = math.sqrt(h*mu/mass)
    delay = empty_span / bulk_speed
    phase_tolerance = 2*math.asin(data["pure_delay_complex_tolerance"]/2)
    limiting_freq = phase_tolerance / (2*math.pi*delay)
    phase_budget = data["small_link_phase_budget_rad"]
    slow_load = data["slower_trial_quanta"]
    slow_freq = data["slower_trial_exchange_Hz"]
    def field(height):
        z = height*d
        return -data["source_G_SI"] * mass*2*load*alpha*(1/z**2 - z/(z*z+d*d)**1.5)
    fields = [field(height) for height in data["receiver_heights_over_separation"]]
    return {
        "free_recoil_hz": recoil, "excitation_energy_over_h_hz": energy,
        "atoms_transferred_per_quantum_equilibrium_contrast": alpha,
        "conditional_net_monopole_atoms": 0, "conditional_dipole_kg_m": 0,
        "link_E_over_h_hz": link, "half_period_s": 0.5/freq,
        "central_contrast_atoms_quadratic_half_period": 2*load*alpha,
        "central_contrast_atoms_full_cosine_half_period": deficit,
        "numerical_refinement_abs_atoms": abs(deficit-coarse),
        "largest_link_phase_along_two_trajectories_rad": peak_phase,
        "lower_visible_contrast_if_declared_error_budget_holds_atoms": minimum,
        "field_atom_redistribution_only_m_s2": fields,
        "far_over_near": fields[1]/fields[0],
        "one_quantum_energy_mass_kg": h*energy/data["vacuum_c_m_s"]**2,
        "one_quantum_rest_mass_shift_magnitude_kg": mass*alpha,
        "same_fluid_pure_delay_design": {
            "bulk_sound_m_s": bulk_speed, "gap_delay_s": delay,
            "complex_gain_error_at_primary_frequency": 2*abs(math.sin(math.pi*freq*delay)),
            "gain_budget_max_frequency_Hz": limiting_freq,
            "small_phase_min_frequency_Hz_for_primary_load": u*load*alpha/phase_budget,
            "largest_linear_load_satisfying_both_bounds": phase_budget*limiting_freq/(u*alpha),
            "slower_trial_first_harmonic_gain_error": 2*abs(math.sin(math.pi*slow_freq*delay)),
            "slower_trial_linear_phase_amplitude_rad": u*slow_load*alpha/slow_freq,
            "slower_trial_half_period_seconds": 0.5 / slow_freq,
            "slower_trial_ideal_central_count": 2*slow_load*alpha,
        },
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = run()
    if parser.parse_args().check:
        assert result == json.loads((HERE/"results.json").read_text(encoding="utf8"))
        print("3053 finite source, time windows and exterior holdout OK")
    else:
        print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()
