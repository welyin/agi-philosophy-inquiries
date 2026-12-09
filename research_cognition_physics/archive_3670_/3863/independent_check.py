"""On-site light shifts and transverse elastic light carry distinct information."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def calc(cfg):
    n = cfg["sites"]
    k = math.pi * cfg["harmonic"] / cfg["number_of_bonds"]
    radii = [cfg["calibration_radius"], cfg["holdout_radius"]]
    width = cfg["width_in_lattice_units_demo"]
    mu = cfg["reference_antinode_collected_photons_design"]
    target = cfg["target_visibility"]
    phase = -math.pi/4
    sites = np.arange(n) - (n-1)/2

    def field(x):
        return np.cos(k*x+phase)

    def density(c):
        left = np.flatnonzero(sites == c-0.5).item()
        result = np.ones(n)
        result[left] += 1
        result[left+1] -= 1
        return result

    # Direct averaging over an even lowest-band wave packet.
    x, weight = np.polynomial.hermite.hermgauss(40)
    field_matrix = field(sites[:,None]+math.sqrt(2)*width*x)
    field_averaged = field_matrix @ (weight/math.sqrt(math.pi))
    intensity_averaged = (field_matrix**2) @ (weight/math.sqrt(math.pi))
    f1 = math.exp(-(k*width)**2/2)
    f2 = math.exp(-(2*k*width)**2/2)
    assert np.allclose(field_averaged, f1*field(sites), atol=1e-14)
    assert np.allclose(intensity_averaged, (1+f2*np.sin(2*k*sites))/2, atol=1e-14)

    summaries = {}
    for c in radii:
        left, right = density(c), density(-c)
        amp = float((left-right) @ field_averaged / f1)
        analytic = 2*math.sqrt(2)*math.sin(k/2)*math.sin(k*c)
        assert abs(amp-analytic) < 1e-13
        common_shift = float((left-1) @ intensity_averaged)
        assert abs((right-1) @ intensity_averaged-common_shift) < 1e-14
        assert abs(common_shift + f2*math.sin(k)*math.cos(2*k*c)) < 1e-14
        v = math.exp(-mu*amp**2/2)
        bound = 4*cfg["per_site_normalized_field_error_bound"] + 4*c*cfg["outgoing_axial_wave_number_bound_rad_per_site"]
        summaries[str(c)] = {
            "same_static_shift_for_both_signs_in_peak_shift_units": common_shift,
            "optical_amplitude_difference_per_reference_amplitude": amp,
            "modulus_squared_per_reference_photon": amp**2,
            "average_photons_lower_bound_in_initially_empty_collected_mode": mu*amp**2/4,
            "overlap_in_the_single_mode": v,
            "optimal_equal_prior_sign_detection_success_one_copy": (1+math.sqrt(1-v**2))/2,
            "reference_photons_max_for_target_single_mode_visibility": -2*math.log(target)/amp**2,
            "optical_amplitude_difference_error_bound_per_reference_amplitude": bound
        }
    c1, c4 = map(str,radii)
    ideal_ratio = summaries[c4]["optical_amplitude_difference_per_reference_amplitude"] / summaries[c1]["optical_amplitude_difference_per_reference_amplitude"]
    dk = cfg["wave_number_half_width_rad_per_site"]
    ks = [k+dk,k-dk]
    geo_ratio = [4*math.cos(ki)*math.cos(2*ki) for ki in ks]
    assert abs(ideal_ratio-4*math.cos(k)*math.cos(2*k)) < 1e-13
    s1, s4 = summaries[c1], summaries[c4]
    observed_near = s1["optical_amplitude_difference_per_reference_amplitude"]
    d1 = s1["optical_amplitude_difference_error_bound_per_reference_amplitude"]
    d4 = s4["optical_amplitude_difference_error_bound_per_reference_amplitude"]
    far_range = [max(0,geo_ratio[0]*(observed_near-d1)-d4), geo_ratio[1]*(observed_near+d1)+d4]
    dc = n*cfg["target_sine_shift_Hz"]/f2
    uncompensated = [value+dc for value in cfg["intended_gap_range_Hz"]]
    assert min(uncompensated)>4*cfg["source_hopping_Hz"]
    return {"amplitude_wavenumber_per_site": k, "static_intensity_wavenumber_per_site": 2*k,
        "single_blue_field_conditional_DC_all_ten_Hz": dc,
        "intended_gap_with_just_this_uncompensated_DC_Hz": uncompensated,
        "largest_possible_source_energy_loss_over_h_Hz": 4*cfg["source_hopping_Hz"],
        "common_Gaussian_form_factor_amplitude": f1, "common_Gaussian_form_factor_intensity_modulation": f2,
        "branches": summaries, "far_near_amplitude_ratio": ideal_ratio, "far_near_dephasing_exponent_ratio": ideal_ratio**2,
        "wavenumber_only_ratio_bound": geo_ratio, "far_normalized_amplitude_from_near_with_error":far_range,
        "far_single_mode_visibility_interval_for_design_mu": [math.exp(-mu*far_range[1]**2/2),math.exp(-mu*far_range[0]**2/2)]}


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    out=calc(json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8")))
    result_file=HERE/"independent_results.json"
    if args.check:
        assert same(out,json.loads(result_file.read_text(encoding="utf-8")))
        print("3863 standing-wave shift, elastic which-way mode and far prediction verified.")
    else:
        result_file.write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
