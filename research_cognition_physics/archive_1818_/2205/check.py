"""Historical mirror-current test with the Si beta-gamma denominator kept explicit."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def branch(f, half, ec, mirror_ft, mirror_ratio):
    return f * half * (1+ec) / (mirror_ft * mirror_ratio)


def predict(row, model, widths):
    measured = [row["f_a"], row["t_half_a_s"], row["ft_b_s"], row["prior_"+model+"_ratio"]]
    cases = itertools.product(*[(x-widths*d, x+widths*d) for x,d in measured])
    values = [branch(f,t,row["electron_capture_ratio_a"],ft,rho) for f,t,ft,rho in cases]
    return [min(values), max(values)]


def overlap(x, y):
    return max(x[0],y[0]) <= min(x[1],y[1])


def counts(receipt):
    n_beta = ((receipt["all_beta_counts"] - receipt["background"])
              * receipt["gamma_events_in_beta_multiplier"] * receipt["parent_fraction"])
    n_gamma = (receipt["all_rate_classes_829_peak_pre_summing"]
               * receipt["annihilation_summing_factor"] * receipt["brems_summing_factor"])
    # Feed the authors' rounded, all-cycle corrected denominators downstream.
    primary = (receipt["corrected_829_coinc_printed"] / receipt["corrected_parent_beta_printed"]
               / receipt["e_gamma_829"] * receipt["beta_eff_over_1058"])
    inclusive = primary * (1+receipt["ec_over_beta_1058"]) / (1+receipt["ec_over_beta_total"])
    fermi = 1 - inclusive * sum(receipt["relative_GT_levels"])
    assert abs(n_beta-receipt["corrected_parent_beta_printed"]) < 1000
    assert abs(n_gamma-receipt["corrected_829_coinc_printed"]) < 12
    assert abs(fermi-CFG["records"]["A26"]["absolute_fraction"][0]) < 1e-6
    return dict(parent_counts_from_rounded_inputs=n_beta, coincidence_from_rounded_inputs=n_gamma,
                positron_829_yield=primary, inclusive_1058_population=inclusive,
                reconstructed_analogue_fraction=fermi)


def rounded(item):
    if isinstance(item,dict):
        return {key:rounded(value) for key,value in item.items()}
    if isinstance(item,list):
        return [rounded(x) for x in item]
    return round(item,10) if isinstance(item,float) else item


def compute():
    rows = CFG["records"]
    out = {"absolute_count_check":counts(CFG["count_receipt_2019"])}
    predictions = {}
    for name, row in rows.items():
        f, half, ec = row["f_a"][0],row["t_half_a_s"][0], row["electron_capture_ratio_a"]
        obs, width = row["absolute_fraction"]
        ft = f * half * (1+ec) / obs
        ratio = ft / row["ft_b_s"][0]
        assert abs(ft-row["printed_ft_a_s"]) < .12
        assert abs(ratio-row["printed_mirror_ratio"][0]) < .00007
        out[name] = {"ft_reconstruction_s":ft, "mirror_ratio_reconstruction":ratio}
        predictions[name] = {}
        for model in ["WS","HF"]:
            central = predict(row,model,0)[0]
            predictions[name][model] = central
            boxes = {}
            for n in [1,2]:
                predicted = predict(row,model,n)
                observed = [obs-n*width,obs+n*width]
                boxes[str(n)] = {"predicted":predicted,"observed":observed,
                                 "overlap":overlap(predicted,observed)}
            out[name][model] = {"predicted":central, "observed_minus_prediction":obs-central,
                                "conditional_width_boxes":boxes}
    si, ca = rows["A26"],rows["A38"]
    obs_si,obs_ca = si["absolute_fraction"][0],ca["absolute_fraction"][0]
    transfer = {}
    for model in ["WS","HF"]:
        # Only the earlier experimental row sets the one common nuisance.
        g_si = 1-predictions["A26"][model]
        g_ca = 1-predictions["A38"][model]
        gain = (1-obs_ca)/g_ca
        transfer[model] = {"gain_from_Ca":gain, "GT_ratio_Si_Ca":g_si/g_ca,
                           "Si_reported_branch_predicted":1-gain*g_si}
    spread = abs(transfer["WS"]["Si_reported_branch_predicted"]-transfer["HF"]["Si_reported_branch_predicted"])
    transfer["model_separation_after_Ca_fit"] = spread
    transfer["half_gap_for_disjoint_equal_width_predictions"] = spread/2
    transfer["independent_calibration_model_separation"] = abs(predictions["A26"]["WS"]-predictions["A26"]["HF"])
    transfer["observed_GT_ratio"] = (1-obs_si)/(1-obs_ca)
    out["one_common_GT_response"] = transfer
    ganil = CFG["GANIL_independent"]
    gh, gb = ganil["half_life_s"][0], ganil["branch_fraction"][0]
    out["GANIL"] = {"new_sample_ft_ratio":ca["f_a"][0]*gh*(1+ca["electron_capture_ratio_a"])/gb/ca["ft_b_s"][0],
                    "observed_minus_TAMU":gb-obs_ca,
                    "WS_at_GANIL_half_life":predictions["A38"]["WS"]*gh/ca["t_half_a_s"][0]}
    r = CFG["alternative"]["Si_a_amplitude_multiplier"]
    b = predictions["A26"]["WS"]
    gt_scale = (1-b*r*r)/(1-b)
    assert 0 < gt_scale and abs(b*r*r+(1-b)*gt_scale-1) < 1e-14
    out["unchanged_half_life_competitor"] = {"GT_width_scale":gt_scale,
                                             "Si_branch_at_modified_current":b*r*r}
    timed = CFG["delayed_test"]
    la,lb = [math.log(2)/t for t in (si["t_half_a_s"][0],timed["t_half_Alm_s"])]
    t = timed["time_from_parent_birth_s"]
    cdf = 1-(la*math.exp(-lb*t)-lb*math.exp(-la*t))/(la-lb)
    norm = cdf/((1+si["electron_capture_ratio_a"])*(1+timed["electron_capture_ratio_b"]))
    out["proposed_double_positron_direct_only"] = {"two_decay_cdf":cdf,
            "WS_including_only_Alm_nonanalogue_bound":
                [norm*b*(1-timed["max_nonanalogue_Alm_90pct"]),norm*b],
            "using_measured_Si_branch_and_unit_Alm_branch":norm*obs_si}
    return rounded(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    payload = json.dumps(compute(),indent=2,sort_keys=True)+"\n"
    path = HERE / "results.json"
    if args.check:
        assert path.read_text(encoding="utf-8") == payload
    else:
        path.write_text(payload,encoding="utf-8")
    print("2205 mirror branches and absolute coincidence receipt PASS", hashlib.sha256(payload.encode()).hexdigest()[:12])
