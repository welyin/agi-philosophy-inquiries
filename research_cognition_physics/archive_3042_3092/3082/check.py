"""Fixed photonic transport, calibration-to-routing and support-coordinate identifiability."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def propagator(generator, length):
    values, vectors = np.linalg.eigh(generator)
    return (vectors * np.exp(-1j * length * values)) @ vectors.conj().T


def port_summary(unitary, inputs):
    probability = abs(unitary) ** 2
    n = len(unitary)
    return {
        "dominant_outputs": [int(1 + np.argmax(probability[:, i-1])) for i in inputs],
        "mirror_output_probabilities": [float(probability[n-i, i-1]) for i in inputs],
    }


def run():
    record = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))
    design = record["published_design"]
    data = record["published_readouts"]
    mech = record["mechanical_example"]
    n = design["N"]
    inputs = design["accessible_inputs"]
    prefactor, slope = design["coupler_prefactor_per_mm"], design["coupler_inv_length_per_um"]
    max_link = prefactor * math.exp(-slope * design["min_spacing_um"])
    link_number = np.arange(1, n)
    weights = np.sqrt(link_number * (n-link_number))
    scale = max_link / max(weights)
    gap = np.log(prefactor / (scale * weights)) / slope
    locations = np.r_[0., np.cumsum(gap)]
    distance = np.abs(locations[:, None] - locations[None, :])
    all_pairs = prefactor * np.exp(-slope * distance)
    np.fill_diagonal(all_pairs, 0.)
    nearest = np.diag(scale * weights, 1) + np.diag(scale * weights, -1)
    next_nearest = nearest + np.diag(np.diag(all_pairs, 2), 2) + np.diag(np.diag(all_pairs, -2), -2)
    predicted_z = math.pi / (2 * scale)
    observed_z = design["reported_best_length_mm"]
    perfect = propagator(nearest, predicted_z)
    assert np.allclose(perfect, (-1j)**(n-1) * np.fliplr(np.eye(n)))
    at_best = {name: port_summary(propagator(model, observed_z), inputs)
               for name, model in [("nearest", nearest), ("next_nearest_extension", next_nearest),
                                   ("all_pair_extension", all_pairs)]}
    assert all(result["dominant_outputs"] == data["dominant_outputs"] for result in at_best.values())
    extra = mech["additional_birefringent_slope_per_mm_per_um"]
    eye, sigma_z = np.eye(n), np.diag([1., -1.])
    def with_support(x, sign):
        # The candidate holds the precompensation at its reference setting for x=0.
        base = np.kron(nearest * np.exp(-slope*x), np.eye(2))
        return propagator(base + sign*x*extra*np.kron(eye, sigma_z), observed_z)
    derivative = mech["finite_derivative_step_um"]
    x = mech["deformation_um"]
    support = []
    for sign in [-1, 1]:
        base = with_support(0., sign)
        higher, lower = with_support(derivative, sign), with_support(-derivative, sign)
        impulse = -1j * base.conj().T @ ((higher-lower)/(2*derivative))
        contrast = float((impulse[0,0] - impulse[1,1]).real)
        predicted = -2*sign*observed_z*extra
        assert abs(contrast-predicted) < 1e-8
        selected = with_support(x, sign)[-2:,:2] @ (np.ones(2)/np.sqrt(2))
        stokes_y = float(2*(selected[0].conjugate()*selected[1]).imag / np.vdot(selected, selected).real)
        assert np.isclose(stokes_y, np.sin(-predicted * x))
        support.append({"sign":sign, "conditional_Stokes_Y_at_displacement":stokes_y,
                        "H_minus_V_conjugate_impulse_in_hbar_per_um":contrast,
                        "H_minus_V_conjugate_impulse_kg_m_per_s":predicted*mech["planck_j_s"]/(2*math.pi)*1e6})
    transmission = 10 ** (-data["propagation_loss_db"]/10)
    insertion = data["output_coincidence_counts_per_s_approx"] / data["input_reference_counts_per_s_approx"]
    return {"calibrated_max_link_per_mm":max_link, "clock_independent_coupling_scale_per_mm":scale,
            "design_spacing_um":gap.tolist(), "predicted_first_mirror_mm":predicted_z,
            "best_reported_minus_prediction_mm":observed_z-predicted_z,
            "relative_length_discrepancy":(observed_z-predicted_z)/predicted_z,
            "mirror_and_perturbation_outputs_at_selected_length":at_best,
            "measured_rate_ratio_relative_to_setup_reference":insertion,
            "measured_propagation_transmission":transmission,
            "one_reported_width_propagation_transmission":[10**(-(data["propagation_loss_db"]+k)/10)
                                               for k in [data["propagation_loss_uncertainty_db"],-data["propagation_loss_uncertainty_db"]]],
            "remaining_throughput_if_losses_factor":insertion/transmission,
            "db_consistency_approx":10**(-data["approx_total_insertion_db"]/10),
            "heldout_conditional_probability_error_upper_bounds_central":[
                math.sqrt(1-f) for f,_ in data["similarity_of_QPT_predicted_state_to_independently_reconstructed_two_photon_output"]],
            "one_reported_width_probability_error_upper_bounds":[math.sqrt(1-f+e) for f,e in
                data["similarity_of_QPT_predicted_state_to_independently_reconstructed_two_photon_output"]],
            "mechanical_model_pair":support}


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    return math.isclose(x,y,abs_tol=1e-34 if 0<abs(x)<1e-20 else 1e-8,rel_tol=1e-8)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    group = args.add_mutually_exclusive_group()
    group.add_argument("--check",action="store_true")
    group.add_argument("--write",action="store_true")
    options = args.parse_args()
    result=run()
    output=HERE/"results.json"
    if options.check:
        assert close(result,json.loads(output.read_text(encoding="utf-8")))
        print("3082 independent length prediction, ports, conditional tests, loss budgets and support impulses checked")
    elif options.write:
        output.write_text(json.dumps(result,indent=2)+"\n", encoding="utf-8")
    else:
        print(json.dumps(result,indent=2))
