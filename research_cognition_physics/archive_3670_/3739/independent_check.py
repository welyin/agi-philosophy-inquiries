"""Local optical recoil for the 3739 silicon rails; calculations use SI units."""

import argparse
import json
import math
from pathlib import Path

H = 6.62607015e-34
HBAR = H/(2*math.pi)
C = 299792458.0


def sideband_moments(eta, occupation):
    # Thermal displacement: the signed line index is a difference of Poisson variates.
    up, down = eta**2*(occupation+1), eta**2*occupation
    def poisson_32(mean):
        return [math.exp(-mean)*mean**n/math.factorial(n) for n in range(32)]
    weights_up = poisson_32(up)
    weights_down = poisson_32(down)
    norm = mean = raw_second = 0.0
    for i, prob_up in enumerate(weights_up):
        for j, prob_down in enumerate(weights_down):
            weight = prob_up*prob_down
            norm += weight
            mean += (i-j)*weight
            raw_second += (i-j)**2*weight
    assert abs(norm-1) < 5e-14
    assert abs(mean-eta**2) < 5e-14
    assert abs(raw_second-mean**2-eta**2*(2*occupation+1)) < 5e-14
    return {"eta": eta, "nbar": occupation, "signed_first": mean,
            "variance": raw_second-mean**2}


def rail(f, wavelength, energy, *, mass):
    omega = 2*math.pi*f
    laser_energy = H*C/wavelength
    x_zpf = math.sqrt(HBAR/(2*mass*omega))
    eta = (4*math.pi/wavelength)*x_zpf
    q = 2*H/wavelength
    photons = energy/laser_energy
    phase = math.pi*f*40e-9
    sinc = math.sin(phase)/phase
    n_kick = (eta*photons)**2
    p_one = eta**2*math.exp(-eta**2)
    assert math.isclose(eta**2*H*f, q*q/(2*mass), rel_tol=1e-14)
    assert math.isclose(eta*photons, (2*energy/C)*x_zpf/HBAR, rel_tol=1e-14)
    return {"f_Hz": f, "lambda_m": wavelength, "blue_pulse_J": energy,
            "illustrative_mass_kg": mass, "point_xzpf_m": x_zpf,
            "per_photon_impulse_kg_m_per_s": q, "single_photon_eta_squared": eta**2,
            "mean_shift_of_all_photons_Hz": eta**2*f, "true_single_mode_shift_at_60deg_Hz": eta**2*f/4,
            "photons_in_pulse_energy": photons, "two_E_over_c_kg_m_per_s": 2*energy/C,
            "coherent_quanta_if_impulsive_unit_projection": n_kick,
            "square_40ns_amplitude_ratio": abs(sinc), "square_40ns_coherent_quanta_at_unit_projection": n_kick*sinc**2,
            "at_least_one_inelastic_95pct_incident_photons_at_T0": math.ceil(-math.log(.05)/eta**2),
            "expected_photons_for_100_first_sideband_events_at_T0": 100/p_one,
            "incident_energy_for_100_first_sideband_events_at_T0_J": 100*laser_energy/p_one}


def calculate():
    return {"rails": {"A": rail(5.2474e9, 1567.0154e-9, 22e-15, mass=1e-16),
                      "B": rail(5.2555e9, 1567.0153e-9, 18e-15, mass=1e-16)},
            "thermal_sideband_check": [sideband_moments(.25,n) for n in (0,.24,3)],
            "two_patches_equal_total_impulse": [{"power_on_plus_fraction": w,
                  "generalized_impulse_over_total": 2*w-1,
                  "coherent_energy_over_unit_projection": (2*w-1)**2} for w in (0,.25,.5,.75,1)]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = Path(__file__).with_name("independent_results.json")
    result = calculate()
    if args.check:
        def compare(saved, value):
            if isinstance(value, dict):
                return saved.keys() == value.keys() and all(compare(saved[k],v) for k,v in value.items())
            if isinstance(value, list):
                return len(saved) == len(value) and all(compare(a,b) for a,b in zip(saved,value))
            return math.isclose(saved,value,rel_tol=1e-13,abs_tol=0.0)
        if not compare(json.loads(path.read_text(encoding="utf-8")), result):
            raise SystemExit("3739 independent mismatch")
        print("3739 independent OK")
    else:
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
