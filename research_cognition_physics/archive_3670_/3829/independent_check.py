"""Thermal difference matrix and physical Ca-ion partner readout on a single source."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def real(value):
    return round(float(np.real(value)), 12)


def sector_check(n, eta):
    # One actual |n,0> input has the same first moments as any diagonal
    # distribution of mean n. j is the coolant occupation after the splitter.
    state = np.array([math.sqrt(math.comb(n,j)) * (1-eta)**((n-j)/2) *
                      (-1j*math.sqrt(eta))**j for j in range(n+1)])
    density = np.outer(state, state.conj())
    j = np.arange(n+1)
    transfer = np.diag(np.sqrt((n-j[:-1]) * (j[:-1]+1)), 1)
    assert np.isclose(np.vdot(state, state), 1)
    coherence = np.trace(density @ transfer)
    assert np.isclose(coherence, -1j*n*math.sqrt(eta*(1-eta)))
    dephased = np.diag(np.diag(density))
    return {"number_distribution_agreement":real(np.max(abs(np.diag(density-dephased)))),
            "coolant_occupation":real(np.dot(np.diag(density), j)),
            "source_occupation":real(np.dot(np.diag(density), n-j)),
            "thermal_signal_by_statistics":real(2*abs(coherence)),
            "coolant_number_twirl_signal":real(2*abs(np.trace(dephased @ transfer))),
            "common_number_twirl_signal":real(2*abs(coherence))}


def entangled_run(eta):
    # Order R (source spin), source motion, then coolant motion.
    vec = np.zeros(8, complex)
    vec[0] = 1/np.sqrt(2)
    vec[6] = np.sqrt((1-eta)/2)
    vec[5] = -1j*np.sqrt(eta/2)
    rho = np.outer(vec,vec.conj())
    digits = np.array([np.unravel_index(i,(2,2,2)) for i in range(8)])
    b = digits[:,2]
    total = digits[:,1:].sum(axis=1)
    target = np.array([1,0,0,-1j]) / np.sqrt(2)
    out = {}
    for name, tags in (("coherent", np.zeros(8)), ("coolant_number_twirl",b), ("common_number_twirl",total)):
        combined = rho * (tags[:,None] == tags[None,:])
        rb = combined.reshape([2]*6).trace(axis1=1,axis2=4).reshape(4,4)
        fidelity = np.vdot(target,rb @ target)
        phase_aligned_coherence = (-1j*rb[0,3]).real
        assert np.isclose(fidelity, (rb[0,0]+rb[3,3])/2+phase_aligned_coherence)
        out[name] = {"target_Bell_probability_all_starts":real(fidelity),
                     "energy_on_coolant":real(rb[1,1]+rb[3,3]),
                     "matched_population_sum":real(rb[0,0]+rb[3,3]),
                     "aligned_coherence":real(phase_aligned_coherence),
                     "minimum_partial_transpose_eigenvalue":real(np.min(np.linalg.eigvalsh(rb.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4))))}
    return out


def calculate(data):
    reported, design = data["reported"], data["held_out_design"]
    eta = design["power_transfer_to_coolant"]
    dmin,dmax = design["gain_differences_quanta_interval"]
    analyzer = design["analysis_mixer_power_interval"]
    min_mix = min(math.sqrt(w*(1-w)) for w in analyzer)
    mean_error = 4*design["max_each_of_four_mean_errors_quanta"]
    physical_min = 4*min_mix*dmin*math.cos(design["relative_phase_error_rad"])
    delta = design["witness_per_setting_stats_halfwidth"]
    num_settings = 3
    n = math.ceil(math.log(2*num_settings/design["joint_failure_probability"])/(2*(delta/2)**2))
    # Common [-1,1] Hoeffding bound; population is narrower, so using it is conservative.
    # One projector average (weight 1/2) and two Pauli correlators (weights 1/4 each).
    systematic = design["witness_per_setting_bias"]
    partner = entangled_run(eta)
    true_fidelity = partner["coherent"]["target_Bell_probability_all_starts"]
    return {"source_spin_contrast_difference":real(reported["spin_contrast_transport_and_recool"]-reported["spin_contrast_delay"]),
            "difference_se_if_fit_errors_independent":real(math.hypot(reported["se_transport_and_recool"],reported["se_delay"])),
            "differential_analyzer":sector_check(design["single_source_occupation_difference"],eta),
            "interval_example":{"coherent_signal_floor_before_measurement":real(physical_min),
                "coherent_observed_lower":real(physical_min-mean_error),
                "coherent_observed_upper":real(2*dmax+mean_error), "erased_max_absolute":real(mean_error)},
            "partner_at_half_exchange":partner, "partner_statistical_design":{"settings":num_settings,
                "starts_per_setting":n,"total_starts":num_settings*n,"total_fidelity_halfwidth":real(delta+systematic),
                "required_unadjusted_Bell_score_strictly_above":real(.5+delta+systematic),
                "ideal_minus_halfwidth":real(true_fidelity-delta-systematic)},
            "coherence_multiplier_needed_for_entanglement_witness":real((1-eta)/(2*math.sqrt(eta)))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    results = calculate(read(HERE / "independent_inputs.json"))
    path = HERE / "independent_results.json"
    if args.check:
        assert read(path) == results
        print("3829 independent: verified")
    else:
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False)+"\n",encoding="utf8")
