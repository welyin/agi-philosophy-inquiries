"""One passive 87Rb interface, its scattering model and a two-pass holdout."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def fmt(values):
    return np.asarray(values).round(8).tolist()


def probabilities(mean):
    vacuum = math.exp(-mean)
    return [vacuum, mean*vacuum, 1-(1+mean)*vacuum]


def calculate(d):
    p = d["coupling_frequencies_over_2pi_MHz"]
    k = p["kex"] + p["ki"]
    g = p["g"]
    bare = 1 - 2*p["kex"]/k
    ram = (2*p["kex"]/k)*g*g/(k*p["gamma"]+2*g*g)
    trans = bare + ram
    # Independent solution of the linear steady-state equations for a single excitation.
    matrix = np.array([[k, 0, 1j*g], [0, k, 1j*g], [1j*g, 1j*g, p["gamma"]]], complex)
    amplitude = np.linalg.solve(matrix, [math.sqrt(2*p["kex"]), 0, 0])
    measured_modes = np.array([1,0]) - math.sqrt(2*p["kex"])*amplitude[:2]
    assert np.allclose(measured_modes, [trans, ram])
    loss = 2*p["ki"]*sum(abs(amplitude[:2])**2) + 2*p["gamma"]*abs(amplitude[2])**2
    assert np.isclose(loss + ram*ram + trans*trans, 1)
    pairs = d["measured_pair_correct_fractions_and_quoted_widths"]
    out = {}
    predicted_axes = []
    observed_axes = []
    for axis in ["poles","equator_pooled"]:
        before = np.array(pairs["fig2b_fixed_read"][axis])
        after = np.array(pairs["fig3_double_heralded"][axis])
        a = before[:,0].sum()-1
        b = after[:,0].sum()-1
        w = before[:,1].sum()
        assert a-w > 0
        # If the two independent stochastic maps have the same slope,
        # composition squares that slope even if the two offsets differ.
        prediction = a*a
        obs_width = after[:,1].sum()
        pred_window = [(a-w)**2, (a+w)**2]
        obs_window = [b-obs_width, b+obs_width]
        inferred_interval = [obs_window[0]/(a+w), min(1, obs_window[1]/(a-w))]
        out[axis] = {
            "fixed_read_contrast": fmt(a),
            "two_pass_predicted": fmt(prediction),
            "two_pass_heldout": fmt(b),
            "observed_minus_predicted": fmt(b - prediction),
            "one_quoted_width_per_input_pred_interval": fmt(pred_window),
            "one_quoted_width_per_input_observed_interval": fmt(obs_window),
            "effective_write_contrast_from_division_not_holdout": fmt(b/a),
            "write_contrast_perturbation_range": fmt(inferred_interval),
        }
        predicted_axes.append(prediction)
        observed_axes.append(b)
    avg = lambda v: (1+(v[0]+2*v[1])/3)/2
    count_w = probabilities(d["write_mean"])
    count_r = probabilities(d["read_mean"])
    measured = d["measured_uniform_axis_mean"]
    fh, sh = measured["fig3_double_heralded"]
    fu, su = measured["double_unheralded"]
    p_nonempty = 1-count_w[0]
    pred_u = 0.5 + p_nonempty*(fh-0.5)
    # This is conditional on treating any nonempty pulse as having the click-sample fidelity.
    eta = np.asarray(d["detector_efficiency_range"])*d["external_output_path"]
    direction_reflect = pairs["fig2b_fixed_read"]["poles"][1][0]
    return {
        "ideal_stationary_symmetric_lambda": {
            "empty_or_dark_transmittance": fmt(bare**2),
            "bright_reflection_unconditional": fmt(ram**2),
            "bright_transmission_unconditional": fmt(trans**2),
            "bright_two_fibre_output_survival": fmt(ram**2+trans**2),
            "intrinsic_cavity_loss_for_bright": fmt(2*p["ki"]*sum(abs(amplitude[:2])**2)),
            "free_space_loss_for_bright": fmt(2*p["gamma"]*abs(amplitude[2])**2),
            "bright_reflection_given_survival": fmt(ram**2/(ram**2+trans**2)),
            "bright_reflection_given_survival_minus_measured_pole_correct": fmt(
                ram**2/(ram**2+trans**2) - direction_reflect),
        },
        "two_pass_contrast_checks": out,
        "mean_double_fidelity_predicted_from_fig2_only": fmt(avg(predicted_axes)),
        "mean_from_rounded_fig3_labels": fmt(avg(observed_axes)),
        "formal_reported_heldout_mean_and_width": [fh, sh],
        "mean_double_residual_reported_minus_predicted": fmt(fh-avg(predicted_axes)),
        "poisson_p0_p1_p2plus_write_read": [fmt(count_w),fmt(count_r)],
        "write_multiple_fraction_given_nonvacuum_before_transmission": fmt(count_w[2]/p_nonempty),
        "vacuum_dilution_model": {
            "pred_unheralded": fmt(pred_u), "observed_unheralded": fu,
            "obs_minus_pred": fmt(fu-pred_u),
            "pred_interval_propagating_heralded_width_only": fmt([pred_u-p_nonempty*sh,pred_u+p_nonempty*sh]),
            "observed_interval_one_width": fmt([fu-su,fu+su]),
        },
        "conditional_external_click_given_photon_at_fibre_output": fmt(eta),
    }


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--paper", type=Path)
    mode = args.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    opt = args.parse_args()
    inp = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    if opt.paper:
        assert hashlib.sha256(opt.paper.read_bytes()).hexdigest() == inp["sha256_authors_published_pdf"]
    result = calculate(inp)
    dest = HERE / "results.json"
    if opt.write:
        dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    else:
        assert result == json.loads(dest.read_text(encoding="utf-8"))
    print("3864 verified: on-resonance input-output amplitudes, two axes and double-swap holdout")
