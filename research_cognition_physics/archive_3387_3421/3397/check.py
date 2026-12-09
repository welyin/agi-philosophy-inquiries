"""Reproduce comparisons with the text and supplementary tables of Bienfait et al."""
import argparse
import json
import math
from itertools import product
from pathlib import Path


ROOT = Path(__file__).parent


def temporal_overlap(window, scale, dephasing, bins, check_direct=False):
    step = window / bins
    edges = [0.5 * (1 + math.tanh((j*step - window/2) / (2*scale)))
             for j in range(bins + 1)]
    probabilities = [(b-a)/(edges[-1]-edges[0]) for a, b in zip(edges, edges[1:])]
    decay = math.exp(-2 * dephasing * step)
    previous = answer = 0.0
    for p in probabilities:
        answer += p*p + 2*p*previous
        previous = decay * (previous + p)
    if check_direct:
        direct = sum(x*y*math.exp(-2*dephasing*step*abs(i-j))
                     for i, x in enumerate(probabilities) for j, y in enumerate(probabilities))
        assert abs(answer - direct) < 1e-12
    return answer


def predict(c, bins, t1, t2, measured_full=None, line_survival=None):
    tau, tf = c["effective_acoustic_return_us"], c["read_final_us"]
    gamma = 1/t2 - 0.5/t1
    overlap = temporal_overlap(tf-tau, c["waveform_inv_kappa_c_us"], gamma, bins)
    stored = math.exp(-tf/t1)
    end_factor = math.exp(-(tf-tau)/t1)*overlap
    if measured_full is None:
        measured_full = line_survival*end_factor
    total = (stored + measured_full)/4
    cross = 0.5*math.sqrt(stored*measured_full/overlap)*math.exp(-gamma*tau)
    return {"P0": total+cross, "Ppi": total-cross, "odd_difference": 2*cross,
            "P_incoherent": total, "D_packet": overlap, "end_factor": end_factor,
            "full": measured_full, "effective_line_survival": measured_full/end_factor}


def tensor_test(table, name, widths):
    single = table[name]["single"]
    forward, reverse = single[1], single[3]
    observed = table[name]["joint"]
    null = forward*reverse
    r = table["printed_decimal_half_unit"]
    ds = widths*table["single_width"] + r
    dj = widths*table["joint_width"] + r
    joint_min = observed - dj
    product_max = (forward+ds)*(reverse+ds)
    # A simple trace-preserving competing channel: share classical flags of Z errors.
    weights = [observed, forward-observed, reverse-observed, 1-forward-reverse+observed]
    assert min(weights) >= 0 and abs(sum(weights)-1) < 1e-12
    assert abs(weights[0]+weights[1]-forward) + abs(weights[0]+weights[2]-reverse) < 1e-10
    return {"predicted_product": null, "observed_joint": observed, "excess": observed-null,
            "display_rounding_plus_two_widths_max_product": product_max,
            "display_rounding_plus_two_widths_min_joint": joint_min,
            "remaining_separation": joint_min-product_max,
            "correlated_identity_Z_weights_II_IZ_ZI_ZZ": weights}


def compute(src):
    c, design = src["controls"], src["analysis_design"]
    tau = c["effective_acoustic_return_us"]
    e, de = c["full_capture_efficiency"]
    t1, dt1 = c["Q1_T1_us"]
    t2, dt2 = c["Q1_T2_Ramsey_us"]
    coarse, fine = design["quadrature_bins"]
    x = predict(c, fine, t1, t2, measured_full=e)
    x0 = predict(c, coarse, t1, t2, measured_full=e)
    convergence = max(abs(x[key]-x0[key]) for key in ("P0", "Ppi", "D_packet"))
    assert convergence < 4e-7
    temporal_overlap(.142, .01, .45, 30, check_direct=True)
    assert abs(temporal_overlap(.142, .01, 0, 100) - 1) < 1e-12
    variations = [predict(c, fine, t1+a*dt1, t2+b*dt2, measured_full=e+d*de)
                  for a, b, d in product((-1, 1), repeat=3)]
    corners = {key: [min(v[key] for v in variations), max(v[key] for v in variations)]
               for key in ("P0", "Ppi", "odd_difference")}
    cal_Q = []
    for q in c["passive_mode_Q_range"]:
        lifetime = q / (2 * math.pi * c["operating_GHz"] * 1000)
        line = math.exp(-tau/lifetime)
        passive = predict(c, fine, t1, t2, line_survival=line)
        cal_Q.append({"Q": q, "lifetime_us": lifetime, "line_survival": line,
                      "full_predicted": passive["full"], "P0": passive["P0"], "Ppi": passive["Ppi"]})
    p0, ppi = src["held_out_half_capture_P0_Ppi"]
    contrast = p0-ppi
    margin = design["population_rounding_half_unit"]
    table = src["process_measurements"]
    return {"full_reference_to_half": x, "corners_one_reported_input_width": corners,
            "grid_change": convergence, "passive_mode_Q_only": cal_Q,
            "mode_fit_survival_only": math.exp(-tau/c["fit_S3_T1_SAW_us"]),
            "observed_minus_reference_model": [p0-x["P0"], ppi-x["Ppi"]],
            "observed_contrast": contrast, "coherence_trace_norm_lower": contrast/2,
            "coherence_lower_with_display_rounding": (contrast-2*margin)/2,
            "phase_pi_gate_ns": 500 / c["phase_drive_MHz"],
            "energy_of_excitation_J": 6.62607015e-34*c["operating_GHz"]*1e9,
            "phase_reversal_energy_difference_J": 6.62607015e-34*c["operating_GHz"]*1e9*contrast,
            "process_joint": {kind: tensor_test(table, kind, design["sensitivity_widths"])
                              for kind in ("uncorrected", "readout_corrected")}}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return float(f"{x:.11g}") if isinstance(x, float) else x


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    inputs = json.loads((ROOT/"inputs.json").read_text(encoding="utf-8"))
    result = rounded(compute(inputs))
    target = ROOT/"results.json"
    if args.check:
        saved = json.loads(target.read_text(encoding="utf-8"))
        # The quadrature change is a difference of already converged binary64 values.
        assert abs(result["grid_change"] - saved["grid_change"]) < 1e-13
        assert {k:v for k,v in result.items() if k != "grid_change"} == {
            k:v for k,v in saved.items() if k != "grid_change"}
        print("3397 check passed")
    else:
        target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2))
