"""Source-tagged checks of Hruby et al.'s atomic reorder and optical energy channels."""
import argparse
import json
from math import isclose, pi
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def energy_from_trace(n, atom_coeff, offset_coeff):
    """Exact line integration per linear piece in light amplitude, in ordinary Hz."""
    theta = atom_coeff * np.sqrt(n)
    offset = offset_coeff * np.sqrt(n)
    bulk = np.sum((offset[-1] - (offset[1:] + offset[:-1]) / 2) * np.diff(theta))
    surface = (offset[-1] - offset[0]) * theta[0]
    return bulk + surface


def run():
    with (HERE / "inputs.json").open(encoding="utf-8") as file:
        inputs = json.load(file)
    data = inputs["reported"]
    design = inputs["prospective_only"]
    counts, counts_spread = data["scattered_photons"]
    release, release_spread = data["release_div_h_Hz"]
    v0, v1 = data["site_offset_start_Hz"][0], data["site_offset_end_Hz"][0]
    jump = data["imbalance_jump"][0]
    linewidth = 4 * pi * data["linewidth_kappa_div_2pi_Hz"]
    flux = linewidth * data["n_in_cavity"][0]
    time = data["duration_ms"][0] / 1000
    bulk = (v1 - v0) * jump / 2
    surface = v0 * jump
    nominal_shift = release / counts
    count_box, energy_box = [counts-counts_spread, counts+counts_spread], [
        release-release_spread, release+release_spread]
    shift_box = [energy_box[0]/count_box[1], energy_box[1]/count_box[0]]
    p = design["counterexample_tail_fraction"]
    exceptional_shift = nominal_shift/p
    assert isclose(sum([counts*(1-p)*0, counts*p*exceptional_shift]),release)
    tail = design["tail_probability_max"]
    upper_mean = (1-tail)*design["core_abs_mean_Hz_max"] + tail*design["tail_abs_shift_Hz_max"]
    # Mathematical trace checks only; they are not observations.
    t = np.linspace(0,1,41)
    for n in (0.1 + t**2, 0.2 + t + 0.25*np.sin(2*pi*t)):
        a, b = 7000, 4200
        np.testing.assert_allclose(energy_from_trace(n,a,b), a*b*(n[-1]-n[0])/2)
        for gain in (0.37, 1.92):
            recal = energy_from_trace(gain*n,a,b)/np.sum(gain*n)
            original = energy_from_trace(n,a,b)/np.sum(n)
            np.testing.assert_allclose(recal, original)
    h = inputs["absolute_SI"]["h_J_s"]
    optical_Hz = inputs["absolute_SI"]["c_m_s"] / (data["pump_wavelength_nm"] * 1e-9)
    interaction = data["onsite_U_div_2pi_Hz"][0]
    trap = data["modeled_max_trap_offset_Hz"]
    assert 0 < upper_mean < shift_box[0]
    return {
        "onset_and_other_edge_resonance_Hz":[interaction-trap, interaction+trap],
        "reported_offset_minus_resonance_Hz":[v0-(interaction-trap),v1-(interaction+trap)],
        "carrier_Hz":optical_Hz,
        "inferred_carrier_optical_energy_of_12000_J":counts*h*optical_Hz,
        "model_released_excitation_energy_J":h*release,
        "carrier_to_excitation_energy_ratio":counts*optical_Hz/release,
        "reconstruction_at_rounded_means_div_h_Hz":{
            "bulk":bulk,"surface":surface,"total":bulk+surface,"minus_paper":bulk+surface-release},
        "leakage_flux_s_inverse":flux,
        "leaked_photon_estimate_from_rate_and_time":flux*time,
        "full_dissipation_requires_signed_mean_blueshift_Hz":nominal_shift,
        "one_spread_rectangle_shift_Hz_not_CI":shift_box,
        "same_carrier_peak_counterexample":{
            "unshifted_photons":round((1-p)*counts),"shifted_photons":round(p*counts),
            "shift_of_exceptional_photons_Hz":exceptional_shift},
        "prospective_upper_limits":{
            "mean_positive_shift_Hz":upper_mean,
            "fraction_of_optically_removed_excitation_at_centres":upper_mean/nominal_shift,
            "fraction_within_specified_input_box":upper_mean/shift_box[0]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--write",action="store_true")
    args = parser.parse_args()
    actual = run()
    target = HERE / "results.json"
    if args.write:
        target.write_text(json.dumps(actual,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    else:
        assert actual == json.loads(target.read_text(encoding="utf-8"))
    print("3868: flux, offsets, common calibration, spectral tail and energy bounds checked")
