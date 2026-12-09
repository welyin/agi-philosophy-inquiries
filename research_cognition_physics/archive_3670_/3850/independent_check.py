"""Single-chain cavity kernel, matching extrema, and free-space optical carrier."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
p = json.loads((HERE / "independent_inputs.json").read_text(encoding="utf-8"))


def site_weight(x, kx, width, waist, cosine):
    """Gaussian average of exp(-q x^2) cos(kx x)^2 at well center x."""
    q = 2 * (1 - cosine**2) / waist**2
    factor = 1 + 2 * q * width**2
    envelope = np.exp(-q * x**2 / factor) / math.sqrt(factor)
    contrast = math.exp(-2 * (kx * width)**2 / factor)
    return envelope * (1 + contrast * np.cos(2 * kx * x / factor)) / 2


def matching_range(weights):
    """Each matching either omits the last edge or occupies it and skips its neighbor."""
    two_back = {0: (0., 0.)}
    previous = dict(two_back)
    for weight in weights:
        current = dict(previous)
        for count, (low, high) in two_back.items():
            a, b = current.get(count + 1, (math.inf, -math.inf))
            current[count + 1] = (min(a, low + weight), max(b, high + weight))
        two_back, previous = previous, current
    return previous


def optical_kernel(nodes, gap, k0, kx, a, width, axis_cosine):
    # A marks the change of the coherent radiated field relative to all monomers.
    u, quadrature = np.polynomial.legendre.leggauss(nodes)
    w = 3/8 * (1 + axis_cosine**2*u**2 + (1-axis_cosine**2)*(1-u**2)/2)
    assert abs(float(quadrature @ w) - 1) < 2e-13

    def elastic_site(x):
        positive = np.exp(1j*kx*x - (width*(k0*u-kx))**2/2)
        negative = np.exp(-1j*kx*x - (width*(k0*u+kx))**2/2)
        return np.exp(-1j*k0*u*x) * (positive + negative)/2

    def changed_field(x):
        return 2*elastic_site(x) - elastic_site(x-a) - elastic_site(x+a)

    first = changed_field(0.)
    second = changed_field(2*a*gap)
    norm = float(quadrature @ (w * abs(first)**2))
    inner = (quadrature * w) @ (first.conj()*second) / norm
    translation = (-1)**gap * np.exp(-1j*k0*u*2*a*gap)
    assert np.max(abs(second-translation*first)) < 1e-13
    assert abs(inner.imag) < 1e-13
    return norm, float(inner.real)


def run():
    a = p["zhou_optical_spacing_nm"] / 1000
    wavelength = p["murch_probe_nm"] / 1000
    k0 = 2 * math.pi / wavelength
    kx = math.pi/(2*a)
    c = kx/k0
    z = p["murch_mirror_separation_um"]/2
    radius = p["murch_mirror_radius_mm"]*1000
    rayleigh = math.sqrt(z*(radius-z))
    waist = math.sqrt(wavelength*rayleigh/math.pi)
    width = a/(math.pi*math.sqrt(2)*p["zhou_freeze_depth_short_lattice_recoil"]**0.25)
    g, kap, gam = [p[key] for key in ("murch_g0_over_2pi_MHz",
                                       "murch_field_HWHM_over_2pi_MHz",
                                       "murch_atomic_HWHM_over_2pi_MHz")]
    cooperativity = g**2/(2*kap*gam)
    shift = g**2/(p["murch_detuning_magnitude_GHz"]*1000)*1e6
    n = p["matter_sites"]
    x = np.arange(1-n,n)*a
    weights = site_weight(x, kx, width, waist, c)
    bonds = 2*weights[1:-1:2]-weights[:-2:2]-weights[2::2]
    box = matching_range(bonds)
    # Independently enumerate small-chain legal markings and quadrature-average the field profile.
    small = bonds[:8]
    for d,(lo,hi) in matching_range(small).items():
        values = [sum(small[i] for i in subset) for subset in itertools.combinations(range(8),d)
                  if all(j-i>1 for i,j in zip(subset,subset[1:]))]
        assert np.allclose([lo,hi],[min(values),max(values)],rtol=0,atol=1e-12)
    gh, ghw = np.polynomial.hermite.hermgauss(32)
    samples = x[:,None] + math.sqrt(2)*width*gh
    field = np.exp(-2*(1-c*c)*samples**2/waist**2) * np.cos(kx*samples)**2
    assert np.max(abs(field@ghw/math.sqrt(math.pi)-weights)) < 2e-14
    ideal = 2*math.exp(-2*(kx*width)**2)
    low,high = box[1]
    eps = p["design_binary_error"]
    eta = p["murch_detected_fraction"]
    visibility = p["design_minimum_visibility"]
    K = -math.log(4*eps*(1-eps))/2
    pair_error = (1-math.sqrt(1-math.exp(-2*K*(low/high)**2)))/2
    overlap_d = [d for d in range(n//2) if box[d][1]>=box[d+1][0]]
    # Independent flat-envelope counterexample. Dipole radiation that is common cancels.
    pairs = {}
    for gap in (1,2,17,34):
        norm,mu = optical_kernel(240, gap, k0, kx, a, width, c)
        check = optical_kernel(256, gap, k0, kx, a, width, c)
        assert np.allclose([norm,mu],check,rtol=0,atol=1e-11)
        coefficient = K*norm*(1-mu)/(cooperativity*ideal**2)
        pairs[str(gap)] = {"elastic_excess_norm_in_single_dipoles": norm,
                           "normalized_mode_real_overlap": mu,
                           "max_visibility_at_ideal_binary_error_and_eta040": math.exp(-coefficient/eta),
                           "min_full_output_efficiency_for_target_visibility": coefficient/-math.log(visibility)}
    Er = p["planck_Js"]**2/(2*p["Rb87_mass_kg"]*(wavelength*1e-6)**2)
    return {"design_scope":"computed, not experimental results of a joint installation",
            "axis_tilt_degrees": math.degrees(math.acos(c)), "TEM00_waist_um":waist,
            "rayleigh_length_um":rayleigh, "well_rms_nm":1000*width,
            "cooperativity_g2_over_2kappaGamma":cooperativity, "single_antinode_pull_Hz":shift,
            "single_pass_phase_per_antinode_atom_rad":2*math.pi*shift*(2*z*1e-6)/299792458,
            "single_dimer_Hz_edge_center":[low*shift,high*shift],
            "single_dimer_edge_over_center":low/high,"center_binary_error_target":eps,
            "edge_binary_error_at_same_exposure":pair_error,
            "all_optical_ports_same_D_extrema_visibility_with_eta040":math.exp(-K*(1-low/high)**2/eta),
            "neighboring_count_ranges_overlap_at_D":overlap_d,
            "intervals_kHz_relative_all_monomers":{str(d):[lo*shift/1000,hi*shift/1000] for d,(lo,hi) in box.items()},
            "flat_mode_helstrom_min_overlap_exponent":K,"flat_mode_width_averaged_per_dimer_pull_Hz":ideal*shift,
            "flat_mode_free_space_one_dimer_translation":pairs,"free_atom_single_emission_recoil_Hz":Er/p["planck_Js"],
            "axial_emission_free_dipole_Er_fraction":(3+c**2)/10}


def round_numbers(obj):
    if isinstance(obj, dict):
        return {key:round_numbers(value) for key,value in obj.items()}
    if isinstance(obj, list):
        return [round_numbers(value) for value in obj]
    if isinstance(obj,(float,np.floating)):
        return float(format(obj,".10g"))
    return obj


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    output = json.dumps(round_numbers(run()), indent=2, ensure_ascii=False)+"\n"
    target = HERE/"independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != output:
            raise SystemExit("frozen output differs")
        print("3850 independent results match")
    else:
        target.write_text(output,encoding="utf-8")
