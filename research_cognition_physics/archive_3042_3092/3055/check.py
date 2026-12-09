"""Fixed-chemical-potential density deficit, trap period and finite-window comparisons."""
import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent

def gaussian_frequency_ratio(amplitude_over_waist, slices=2048):
    # Normalize the exact period integral to its harmonic limit.
    a = 2 * amplitude_over_waist**2
    total = 0.
    for i in range(slices):
        angle = (i+0.5)*math.pi/(2*slices)
        value = a*math.cos(angle)**2
        total += math.exp(a/2)*math.sqrt(value/math.expm1(value)) if value else 1.
    return slices/total

def run():
    inputs = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    constants = json.loads((HERE/inputs["constants"]).read_text(encoding="utf8"))["constants"]
    h, m = constants["h_Js"], constants["mass_Rb87_kg"]
    data, other = inputs["fritsch"], inputs["becker"]
    atoms, dn = data["N"]
    radius, dr = data["half_length_um"]
    mu, dm = data["mu_over_h_Hz"]
    trap, dt = data["axial_trap_Hz"]
    obs, do = data["observed_frequency_Hz"]
    def axial_sound(mu_hz):
        return 1e3 * math.sqrt(h*mu_hz/(2*m))
    def missing(atoms, length_um, mu_hz):
        n_line = 15 * atoms / (16 * length_um*1e-6)
        width = h/(2*math.pi*math.sqrt(m*h*mu_hz))
        return 8/3 * n_line * width

    reduced = gaussian_frequency_ratio(other["measured_amplitude_um"]/other["trap_waist_um"])
    assert abs(reduced-gaussian_frequency_ratio(other["measured_amplitude_um"]/other["trap_waist_um"],512)) < 1e-12
    window = inputs["aperture_example"]
    return {
        "axial_sound_prediction_box_mm_s":[axial_sound(mu-dm),axial_sound(mu+dm)],
        "axial_sound_measured_mm_s":data["observed_axial_sound_mm_s"],
        "planar_frequency_box_Hz":[(trap-dt)/math.sqrt(2),(trap+dt)/math.sqrt(2)],
        "nearest_planar_to_observation_gap_Hz":(trap-dt)/math.sqrt(2)-(obs+do),
        "inferred_inertial_to_trap_mass_box":[((trap-dt)/(obs+do))**2,((trap+dt)/(obs-do))**2],
        "vortex_candidate_frequencies_Hz":[trap/math.sqrt(eta) for eta in data["transverse_candidates_eta"]],
        "conditional_static_missing_count_model":missing(atoms,radius,mu),
        "static_missing_count_input_width_box":[missing(atoms-dn,radius+dr,mu+dm),missing(atoms+dn,radius-dr,mu-dm)],
        "planar_1d_psf_certified_fraction":window["minimum_retained_psf_probability"]*math.tanh(window["interior_half_width_over_core"]),
        "independent_trap_gaussian_over_harmonic_freq":reduced,
        "independent_gaussian_Hz":reduced*other["harmonic_prediction_Hz"],
        "independent_excess_above_reported_upper_Hz":reduced*other["harmonic_prediction_Hz"]-sum(other["observed_Hz"])
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    result = run()
    if parser.parse_args().check:
        assert result == json.loads((HERE/"results.json").read_text(encoding="utf8"))
        print("3055 matter deficit and trap readout comparisons OK")
    else:
        print(json.dumps(result,indent=2))
if __name__ == "__main__":
    main()
