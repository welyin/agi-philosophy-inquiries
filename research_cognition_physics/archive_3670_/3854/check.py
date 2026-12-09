"""Reproduce Welte et al. two-atom carving from text/table inputs."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))


def check_operator_identities(r):
    # Basis uu, ud, du, dd. After a collective pi pulse the two odd
    # alternatives are exchanged, a known unitary on the retained subspace.
    eye = np.eye(2, dtype=complex)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    p_odd = np.diag([0,1,1,0])
    p_even = np.eye(4) - p_odd
    per_axis = []
    for generator in (x, y):
        u = (eye - 1j*generator) / math.sqrt(2)
        pair = np.kron(u, u)
        per_axis.append(pair.conj().T @ p_even @ pair)
    observable = np.zeros((4,4))
    observable[1,2] = observable[2,1] = 1
    np.testing.assert_allclose(per_axis[0] + per_axis[1] - np.eye(4), observable, atol=8e-16)
    amplitude = (r[0] - r) / 2
    D = np.diag(amplitude[[2,1,1,0]])
    flip = np.kron(-1j*y, -1j*y)
    np.testing.assert_allclose(D @ flip @ D, amplitude[1]**2 * flip @ p_odd, atol=1e-15)


def compute():
    c = I["cavity_angular_frequencies_over_2pi_MHz"]
    g2, k, out, gamma = c["g"]**2, c["kappa"], c["kappa_out"], c["gamma"]
    count = np.arange(3)
    r = 1 - 2*out*gamma / (count*g2 + k*gamma)
    pf = (r-r[0])**2 / 4
    s = 4*out*gamma*count*g2 / (count*g2 + k*gamma)**2
    check_operator_identities(r)
    settings = I["protocol"]
    n = settings["mean_incident_each"]
    vis = math.exp(-2*n*s[1])
    scan, scan_width = I["independent_parity_scan_psi_plus_offset"]
    table = I["table_I"]
    even_rotations = [table[t]["odd"] for t in ("Phi_minus", "Phi_plus")]
    inferred_scan = 1 - sum(p for p,_ in even_rotations)
    conservative_width = sum(w for _,w in even_rotations)
    success, success_width = settings["reported_success_per_trial"]
    mean_det = settings["mean_detected_each"]
    d1,d2 = settings["conditional_D_given_detection_stages"]
    F = {name: row["F"] for name,row in table.items()}
    overlap = {}
    for name, params in table.items():
        pop = params["odd"][0] if name.startswith("Psi") else sum(params[st][0] for st in ("upup","downdown"))
        overlap[name] = 2*params["F"][0] - pop
    cross_single = I["single_carve_comparison"]
    alpha = math.pi * cross_single["alpha_over_pi"]
    return {
        "signed_reflection_amplitudes_for_R": r.tolist(),
        "A_to_D_probability_per_matched_incident_single_photon": pf.tolist(),
        "author_scattering_coefficient": s.tolist(),
        "single_Fock_photon_per_step_success_same_pair_preparation": float(.5*pf[1]**2),
        "coherent_incident_two_pulses_perfect_detection_no_background": float(.5*(-math.expm1(-n*pf[1]))**2),
        "scattering_only": {"odd_coherence_in_full_ideal_odd_preparation": vis,
                            "ideal_rotation_Bell_fidelity": (1+vis)/2},
        "atomic_records": {
            "two_rotated_population_rows_predict_parity_offset": inferred_scan,
            "linear_interval_sum_of_one_widths": conservative_width,
            "dedicated_scan": [scan,scan_width],
            "psi_plus_F_from_independent_population_and_reported_scan_rounded": .5*(table["Psi_plus"]["odd"][0]+scan),
            "signed_target_coherence_factors_inferred_from_F_and_populations_not_independent": overlap,
            "minimum_branch_offset_needed_common_triplet_F_central": (F["Phi_minus"][0]-F["Psi_plus"][0])/2,
            "minimum_branch_offset_needed_common_triplet_F_one_width_each": (
                F["Phi_minus"][0]-F["Phi_minus"][1]-F["Psi_plus"][0]-F["Psi_plus"][1])/2,
        },
        "success_bookkeeping": {
            "published_conditional_flip_product": d1*d2,
            "rare_count_approximation_in_measured_detector_units": mean_det**2*d1*d2,
            "published_threshold_herald_per_protocol_trial": [success,success_width],
            "attempts_per_registered_herald_central": 1/success,
            "success_weighted_conditional_Psi_plus_overlap": success*F["Psi_plus"][0],
            "example_unheralded_flag_omitted_overlap_unconstrained_interval": [
                success*F["Psi_plus"][0], success*F["Psi_plus"][0]+1-success],
        },
        "single_pulse_distinct_protocol": {
            "ideal_binary_filter_acceptance": 1-math.cos(alpha/2)**4,
            "ideal_binary_filter_F": 4*math.cos(alpha/2)**2 / (3 + math.cos(alpha)),
            "published": cross_single
        }
    }


def matches(a, b):
    if isinstance(a, dict):
        return a.keys()==b.keys() and all(matches(a[k],b[k]) for k in a)
    if isinstance(a, list):
        return len(a)==len(b) and all(matches(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=2e-14,rel_tol=2e-12)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = compute()
    target = HERE / "results.json"
    if args.check:
        assert matches(result,json.loads(target.read_text(encoding="utf8")))
    else:
        target.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print("3854 reflection, full-attempt accounting and two-axis population holdout checked")
