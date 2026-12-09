"""Acoustic translations, independently normalized neutron/photon ports and isotope contrasts."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def pair_amplitudes(m1, m2, b1, b2, parity):
    root = math.sqrt(m1 + m2)
    acoustic = (b1 + parity*b2) / root
    optical = (b1*math.sqrt(m2/m1) - parity*b2*math.sqrt(m1/m2)) / root
    assert np.isclose(acoustic**2 + optical**2, b1*b1/m1 + b2*b2/m2)
    return acoustic, optical


def interval(box):
    return [min(box), max(box)]


def calculate(cfg):
    k, kerr = cfg["b_potassium_fm"]
    b35, e35 = cfg["b_chlorine_35_fm"]
    b37, e37 = cfg["b_chlorine_37_fm"]
    frac, ef = cfg["natural_fraction_35"]
    measured, _ = cfg["natural_chlorine_refractometer_fm"]
    mk = cfg["potassium_mass_u"]
    m35, m37 = cfg["chlorine_masses_u"]
    mean_b = frac*b35 + (1-frac)*b37
    mix_range, zero_range = [], []
    for s1,s2,s3 in itertools.product((-1,1),repeat=3):
        cf, b1, b2 = frac+s1*ef, b35+s2*e35, b37+s3*e37
        mix_range.append(cf*b1 + (1-cf)*b2)
        zero_range.append((k+s1*kerr-b2)/(b1-b2))
    assert min(mix_range) < measured < max(mix_range)
    area_ratio = ((k-measured)/(k+measured))**2
    B, lattice = cfg["thermal_effective_B_A2"], cfg["illustrative_lattice_constant_A"]
    # D(G) = exp[-B (sin theta/lambda)^2] = exp[-B |G|^2/(16 pi^2)].
    thermal_ratio = math.exp(2*B*(12-3)/(4*lattice*lattice))
    gamma_low, gamma_high = cfg["gamma_abs_F_111_222"]
    gamma_ratio = (gamma_low/gamma_high)**2
    x_dark = (k-b37)/(b35-b37)
    x_opt = (k*m37/mk - b37)/(b35-b37 + k*(m37-m35)/mk)
    iso = {}
    for name, x in [("chlorine_35", 1.),("chlorine_37", 0.),("odd_acoustic_null",x_dark),
                    ("even_virtual_crystal_optical_null", x_opt)]:
        mcl, bcl = x*m35+(1-x)*m37, x*b35+(1-x)*b37
        even = pair_amplitudes(mk,mcl,k,bcl,1)
        odd = pair_amplitudes(mk,mcl,k,bcl,-1)
        variance = (k*k/mk+x*b35*b35/m35+(1-x)*b37*b37/m37
                    - (k+bcl)**2/(mk+mcl))
        iso[name] = {"fraction_35": x, "even_ac_opt": even, "odd_ac_opt": odd,
                     "odd_even_acoustic_intensity": (odd[0]/even[0])**2,
                     "all_internal_even_recoil_weight_per_pair": variance}
    assert abs(iso["odd_acoustic_null"]["odd_ac_opt"][0])<1.e-12
    assert abs(iso["even_virtual_crystal_optical_null"]["even_ac_opt"][1])<1.e-12
    assert iso["even_virtual_crystal_optical_null"]["all_internal_even_recoil_weight_per_pair"] > 0
    # An arbitrary positive translation-invariant network, no fitted force constants.
    mass = np.array([mk, m35, mk, m37, mk, m37])
    incidence = np.eye(len(mass)) - np.roll(np.eye(len(mass)),1,axis=1)
    stiffness = incidence.T @ np.diag([.8,1.3,.6,1.8,4.1,.45]) @ incidence
    mass_norm = np.sqrt(mass)
    eig, eigvec = np.linalg.eigh(stiffness/np.outer(mass_norm,mass_norm))
    assert abs(eig[0])<1e-13 and eig[1]>0
    assert np.isclose(abs(eigvec[:,0] @ mass_norm)/np.linalg.norm(mass_norm), 1)
    readout = np.array([k,b35,k,b37,k,b37])/mass_norm
    assert np.isclose(np.sum((readout@eigvec[:,1:])**2),
                      readout@readout - np.sum(readout*mass_norm)**2 / mass.sum())
    sk,s35,s37 = cfg["absorption_2200_mps_barns_K_35_37"]
    scale = 100/(2*cfg["thermal_neutron_wavelength_A"]*1e5)
    imag_residual = scale*(sk - (x_dark*s35+(1-x_dark)*s37))
    norm_m = x_dark*m35 + (1-x_dark)*m37
    zero_mode_norm_error = cfg["finite_window_mode_norm_error"]
    port_norm = math.sqrt(k*k/mk + k*k/norm_m)
    even_amplitude = 2*k / math.sqrt(mk+norm_m)
    leak = zero_mode_norm_error*port_norm
    return {
        "natural_chlorine_from_isotopes_fm":mean_b,
        "single_reported_width_input_box_fm":interval(mix_range),
        "observed_natural_minus_predicted_fm":measured-mean_b,
        "natural_reduced_nuclear_odd_even_equal_D":area_ratio,
        "natural_reduced_nuclear_111_222_including_common_thermal_envelope":area_ratio*thermal_ratio,
        "photon_measured_elastic_F_ratio_squared":gamma_ratio,
        "natural_soft_acoustic_111_222_ratios_after_flux_before_projection": {
            "neutron":area_ratio*thermal_ratio, "electron_density_photon":gamma_ratio},
        "longitudinal_with_Q_squared_included":{
            "neutron":area_ratio*thermal_ratio/4, "electron_density_photon":gamma_ratio/4},
        "odd_optimal_fraction_one_reported_width_box":interval(zero_range),
        "isotopes":iso,
        "absorption_only_imaginary_difference_fm":imag_residual,
        "absorption_only_reduced_dark_bright_ratio":(imag_residual/(2*k))**2,
        "finite_window_1pct_mode_reduced_intensity_ratio_bound_at_ideal_null":(leak/(even_amplitude-leak))**2,
        "units":"mode amplitudes fm/sqrt(u), internal energy-weighted recoil fm^2/u; numbers are not counts"
    }


def rounded(value):
    if isinstance(value, dict):
        return {key: rounded(item) for key,item in value.items()}
    if isinstance(value, (list,tuple)):
        return [rounded(item) for item in value]
    if isinstance(value,float):
        return round(value,10)
    return value


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=rounded(calculate(json.loads((HERE/"inputs.json").read_text(encoding="utf8"))))
    result=HERE/"results.json"
    if args.check:
        if data!=json.loads(result.read_text(encoding="utf8")):
            raise SystemExit("3142: stored result differs")
        print("3142: coherent zone ratios, isotope nulls and heterogenous recoil sum checked")
    else:
        result.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")

