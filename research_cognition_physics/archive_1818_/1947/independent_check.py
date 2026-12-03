"""Free-carrier spectral bounds and a separate equilibrium check (Kaindl et al.)."""
import argparse
import hashlib
import json
import math
from pathlib import Path


E_CHARGE = 1.602176634e-19
K_B = 1.380649e-23
HBAR = 6.62607015e-34 / (2 * math.pi)
M_E = 9.1093837139e-31
MEV = E_CHARGE / 1000
MU = 0.054 * M_E
WIDTH = 14e-9


def window_share(low, high, damping):
    return 2 / math.pi * (math.atan(high / damping) - math.atan(low / damping))


def peak_ceiling(sheet_density_cm2, energy_mev):
    # Per-well 3D conductivity, expressed in inverse ohm centimetres.
    weight = sheet_density_cm2 * 1e4 * E_CHARGE ** 2 / (WIDTH * MU)
    return weight * HBAR / (2 * energy_mev * MEV) / 100


def saha_scale(temperature, binding_mev):
    prefactor_cm2 = MU * K_B * temperature / (2 * math.pi * HBAR**2) / 1e4
    return prefactor_cm2 * math.exp(-binding_mev * MEV / (K_B * temperature))


def bound_fraction(temperature, density, binding_mev):
    ratio = saha_scale(temperature, binding_mev) / density
    return 2 / (2 + ratio + math.sqrt(ratio * (ratio + 4)))


def temp_for_fraction(density, binding_mev, fraction):
    low, high = 1.0, 1000.0
    assert bound_fraction(low, density, binding_mev) > fraction > bound_fraction(high, density, binding_mev)
    for _ in range(75):
        middle = (low + high) / 2
        if bound_fraction(middle, density, binding_mev) > fraction:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def soft_pin_relative_error(energy, width, pin):
    return pin**2 / math.hypot(energy * width, energy**2 - pin**2)


def compute():
    low, high, damping = 2., 12., 4.8
    optimum = math.sqrt(low * high)
    max_band = window_share(low, high, optimum)
    for exponent in range(-300, 301):
        gamma = optimum * 10 ** (exponent / 50)
        assert window_share(low, high, gamma) <= max_band + 1e-14
    photon_energy_ev = 1.540
    fluence_j_cm2 = 0.14e-6
    incident_per_well = fluence_j_cm2 / (photon_energy_ev * E_CHARGE) / 10
    temperature, binding, pin = 20., 7.7, 0.2
    saha_rows = []
    for density in (1e10, 2e10, 4e10):
        f = bound_fraction(temperature, density, binding)
        assert math.isclose(density * (1-f)**2/f, saha_scale(temperature,binding), rel_tol=1e-13)
        saha_rows.append(dict(N_cm2=density, min_f_nonnegative_binding=bound_fraction(temperature,density,0),
                              f_at_published_binding=f,
                              T_K_for_ten_percent=temp_for_fraction(density,binding,0.1)))
    for i in range(1001):
        energy = low + (high - low) * i / 1000
        free = 1 / (damping - 1j * energy)
        pinned = 1 / (damping - 1j * (energy - pin**2 / energy))
        relative_error = abs(pinned - free) / abs(free)
        assert math.isclose(relative_error,soft_pin_relative_error(energy,damping,pin),abs_tol=1e-14)
        assert relative_error <= soft_pin_relative_error(low,damping,pin) + 1e-14
    return {
        "source": "Kaindl et al., Phys. Rev. B 79, 045320 (2009), doi:10.1103/PhysRevB.79.045320",
        "input_type": "Published text, figure captions as text, and Eqs. 3,7,10. No values extracted from plots.",
        "wells": {"count":10, "width_nm":14, "mu_over_electron_mass":0.054,
                  "probe_window_meV":[low,high], "high_T_drude_width_meV":damping},
        "drude_window": {"optimal_width_meV":optimum, "max_fraction_any_positive_mixture":max_band,
                         "fraction_published_high_T_width":window_share(low,high,damping)},
        "test_at_7_meV": {"incident_fluence_microJ_cm2":0.14, "resonant_photon_eV":photon_energy_ev,
                          "incident_photons_per_well_cm2":incident_per_well,
                          "ceiling_all_incident_convert_S_per_cm":peak_ceiling(incident_per_well,7),
                          "ceiling_published_pump_density_estimate_S_per_cm":peak_ceiling(2.1e10,7)},
        "independent_density_checks_per_well_cm2": {
            "hot_300K_fit_and_pump":[2.0e10,1.9e10],
            "cold_6K_fit_and_pump":[2.7e10,2.1e10]},
        "thermal_check": {"T_K":temperature, "binding_meV":binding,
                          "textual_late_fraction_20K_approx":0.85, "density_sensitivity_cases":saha_rows,
                          "Nmax_for_f_at_most_0p1_if_nonnegative_binding_cm2":saha_scale(temperature,0)*.1/.9**2,
                          "N_for_f_0p1_at_7p7meV_cm2":saha_scale(temperature,binding)*.1/.9**2,
                          "N_for_f_0p85_at_7p7meV_cm2":saha_scale(temperature,binding)*.85/.15**2},
        "soft_pin": {"gap_meV":pin, "damping_meV":damping,
                     "window_max_relative_complex_error":soft_pin_relative_error(low,damping,pin),
                     "test_energy_meV":.02, "relative_complex_error_at_test":soft_pin_relative_error(.02,damping,pin),
                     "one_probe_period_at_test_ps":2*math.pi*HBAR/(.02*MEV)*1e12},
    }


def stable(value):
    if isinstance(value, dict):
        return {key:stable(item) for key,item in value.items()}
    if isinstance(value, list):
        return [stable(item) for item in value]
    return float(f"{value:.11g}") if isinstance(value,float) else value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = stable(compute())
    path = Path(__file__).with_name("independent_results.json")
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.check:
        if json.loads(path.read_text(encoding="utf-8")) != result:
            raise SystemExit("Stored results differ")
    else:
        path.write_text(encoded, encoding="utf-8")
    print(hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:12])
