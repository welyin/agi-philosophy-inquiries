"""Contact shift, position holdout and spin-coherence cost of moving the same pair."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def strength(nu):
    return nu*math.exp(math.lgamma((1-nu)/2) - math.lgamma(1-nu/2))


def root(lam):
    lo, hi = 0., 1.
    for _ in range(52):
        mid = (lo+hi)/2
        if strength(mid) < lam:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


def digamma(x):
    ans = 0.
    while x < 12:
        ans -= 1/x
        x += 1
    z = 1/x**2
    return ans + math.log(x) - .5/x - z*(1/12-z*(1/120-z*(1/252-z/240)))


def relative_radius(nu):
    log_slope = 1/nu + (digamma(1-nu/2) - digamma((1-nu)/2))/2
    return nu + .5 - .5/log_slope


def independent_basis(nu, terms):
    # |2k> expansion at contact and adjacent odd coefficients of y|psi>.
    k = np.arange(terms-1, dtype=float)
    amplitudes = np.r_[1., np.cumprod(-np.sqrt((2*k+1)/(2*k+2)))]
    coeff = amplitudes/(nu-2*np.arange(terms))
    coeff /= np.linalg.norm(coeff)
    odd = np.sqrt((2*np.arange(terms)+1)/2)*coeff
    odd[:-1] += np.sqrt((2*k+2)/2)*coeff[1:]
    return float(odd @ odd)


def work_source(width, delta):
    levels = 1+math.floor(width/delta)
    indices = np.arange(1,levels+1)
    source = np.sin(math.pi*indices/(levels+1))
    source /= np.linalg.norm(source)
    coherence = float(source[1:] @ source[:-1])
    assert abs(coherence-math.cos(math.pi/(levels+1))) < 2e-14
    return levels, (1+coherence)/2


def run():
    data = json.loads((HERE/"inputs.json").read_bytes())
    parent = json.loads((HERE/data["same_source"]).read_bytes())
    half = parent["half_packet_gap"]
    assert parent["two_prepaid_children_return_banks"] == 2*half
    cases = []
    for g, correction in zip(data["g_in_single_particle_oscillator_units"],
                             data["finite_aspect_ratio_corrections_to_energy_N1_table_S6"]):
        nu = root(g/math.sqrt(2))
        assert abs(strength(nu) - g/math.sqrt(2)) < 1e-12
        radius = relative_radius(nu)
        direct = independent_basis(nu, data["relative_harmonic_basis_even_terms"])
        assert abs(radius-direct) < 2e-7
        # Independent finite change of the oscillator strength, with dimensional g held fixed.
        h = 1e-5
        energy = lambda w: w*(.5+root(g/math.sqrt(2*w)))
        assert abs((energy(1+h)-energy(1-h))/(2*h)-radius) < 2e-9
        levels, fidelity = work_source(data["example_program_bandwidth_in_hbar_omega"],nu)
        cases.append({"g_paper":g, "singlet_triplet_shift_in_hbar_omega":round(nu,8),
                      "relative_mean_square_in_a_rel_squared":round(radius,8),
                      "direct_basis_mean_square":round(direct,8),
                      "singlet_split_gap_model_energy":round(half*(1-nu),8),
                      "triplet_split_gap_model_energy":half,
                      "ladder_occupied_levels_with_width_one_hbar_omega":levels,
                      "optimal_partner_echo_for_this_ladder":round(fidelity,8),
                      "published_model_correction_to_rf_energy_not_to_radius":correction})
    (_, _), (gap02,d02), (gap24,d24) = data["separate_trap_full_depth_levels_kHz_01_02_24"]
    difference = gap02-gap24
    assert difference > (d02+d24)
    return {"ideal_1D_predictions_not_measured_sizes_or_echoes":cases,
            "separate_Zuern_noninteracting_trap_full_depth":
                {"two_step_spacing_difference_kHz":round(difference,6),
                 "difference_interval_kHz_if_printed_errors_are_hard_radii":
                     [round(difference-d02-d24,6),round(difference+d02+d24,6)]},
            "exact_sharp_energy_diagonal_source_echo_if_both_paths_completed":.5}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    dest=HERE/"results.json"
    payload=(json.dumps(run(),indent=2)+"\n").encode()
    if parser.parse_args().check:
        if dest.read_bytes()!=payload:
            raise ValueError("Relative spectrum, imaging or work-source check changed")
    else:
        dest.write_bytes(payload)
    print("2115 trapped pair contact and common payment",hashlib.sha256(payload).hexdigest()[:12])
