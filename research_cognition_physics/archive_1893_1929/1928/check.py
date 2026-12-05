"""Test held-out radial ratios and a common-scale shape contrast from CLEO Tables II--V."""
import argparse
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent


def common_baseline(boxes, multipliers):
    if any(k <= 0 for k in multipliers):
        raise ValueError("Rate multipliers must be positive.")
    lower = max(lo / k for (lo, _), k in zip(boxes, multipliers, strict=True))
    upper = min(hi / k for (_, hi), k in zip(boxes, multipliers, strict=True))
    return [lower, upper] if lower <= upper else None


def dot(coeff, values):
    return math.fsum(c * v for c, v in zip(coeff, values, strict=True))


def std_range(coeff, marginal):
    """Sharp over PSD correlation matrices (polygon inequality for vector lengths)."""
    lengths = [abs(c) * s for c, s in zip(coeff, marginal, strict=True)]
    total = sum(lengths)
    return [max(0, 2 * max(lengths) - total), total]


def radial_checks(row, coeff):
    a, b, c = row
    return {"double_21": b/a, "double_31": c/a,
            "d21": b-a, "d23": b-c, "middle_contrast": dot(coeff, row)}


def calculate(inp):
    tab = inp["table_V"]
    r = tab["R"]
    masses = inp["peak_energy_GeV"]
    w = math.log(masses[2]/masses[1]) / math.log(masses[2]/masses[0])
    coeff = [-w, 1, -(1-w)]
    assert abs(sum(coeff)) < 1e-15 and abs(dot(coeff, list(map(math.log, masses)))) < 2e-15
    bounds = [sum(x) for x in zip(tab["stat"], tab["syst"], tab["shape_model"])]
    boxes = [[x-y,x+y] for x,y in zip(r,bounds)]
    ratio_windows = [[boxes[j][0]/boxes[0][1],boxes[j][1]/boxes[0][0]] for j in (1,2)]
    checks = radial_checks(r, coeff)
    allowed_shift = dot(list(map(abs, coeff)), bounds)
    branch_rows = {}
    for method, templates in inp["table_III_values"].items():
        for template,row in templates.items():
            branch_rows[method + "__" + template] = radial_checks(row, coeff)
    extrema = {key:[min(a[key] for a in branch_rows.values()),max(a[key] for a in branch_rows.values())]
               for key in checks}
    assert extrema["d21"][0] > 0 and extrema["d23"][0] > 0
    assert extrema["middle_contrast"][0] > 0
    witness = [1,.83,1.45]
    assert all(lo <= k <= hi for (lo,hi),k in zip(ratio_windows,witness[1:]))
    assert common_baseline(boxes, witness) is None
    common = common_baseline(boxes,[1]*3)
    assert all(abs(a-b)<1e-12 for a,b in zip(common,[2.51,3.08]))
    # Rounded denominators, not photon counts reported by a detector.
    t2 = inp["table_II"]
    counts = [n*f for n,f in zip(t2["N_million"],t2["f_ggg"])]
    theory = inp["theory_choice"]
    beta0 = 11-2*theory["n_light_flavours"]/3
    transport = {}
    for inv in (theory["fixed_inverse_alpha_em"],theory["alternate_inverse_alpha_em"]):
        k = theory["singlet_colour_coefficient"]*theory["charge_b_over_e"]**2/inv
        alpha1 = k / (r[0]/100)
        couplings = [1/(1/alpha1 + beta0*math.log(m/masses[0])/(2*math.pi)) for m in masses]
        pred = [100*k/alpha for alpha in couplings]
        assert abs(dot(coeff,pred)) < 1e-12
        transport[str(inv)] = {"alpha1_effective_LO":alpha1,"R_pred_percent":pred,
                               "observed_minus_pred_percent_points":[a-b for a,b in zip(r,pred)]}
    return {
        "central":checks, "constant_1S_trained_R_percent":[r[0]]*3,
        "one_loop_transport":transport,
        "slope_free_weights_of_1S_3S":[w,1-w],
        "min_max_abs_residual_from_any_affine_log_scale_at_central_values":
            abs(checks["middle_contrast"])/2,
        "same_min_max_residual_range_over_shared_table_III_interpolations":
            [v/2 for v in extrema["middle_contrast"]],
        "deterministic_error_sensitivity":{
            "one_sum_of_reported_widths_per_state":boxes,"common_constant_percent":common,
            "individual_double_ratios":ratio_windows,"jointly_impossible_despite_individual_windows":witness,
            "middle_contrast_interval":[checks["middle_contrast"]-allowed_shift,checks["middle_contrast"]+allowed_shift],
            "scale_all_bounds_needed_for_constant":max((r[j]-r[i])/(bounds[i]+bounds[j])
                                                       for i in range(3) for j in range(3)),
            "stat_only_sharp_std_middle_contrast":std_range(coeff,tab["stat"]),
            "syst_only_sharp_std_middle_contrast_if_marginal_SD":std_range(coeff,tab["syst"]),
            "maximum_change_of_middle_contrast_with_shape_model_budgets":
                dot(list(map(abs,coeff)),tab["shape_model"])
        },
        "matched_extraction_centres":branch_rows,"full_common_template_interpolation_extrema":extrema,
        "table_II_rounded_rate_account":{
            "inferred_Nggg_million":counts,"implied_Ngamma_gg_million":[n*x/100 for n,x in zip(counts,r)]}
    }


def tidy(data):
    if isinstance(data,dict):
        return {k:tidy(v) for k,v in data.items()}
    if isinstance(data,list):
        return [tidy(v) for v in data]
    return round(data,10) if isinstance(data,float) else data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    check_only = parser.parse_args().check
    inputs = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    result = tidy(calculate(inputs))
    rendered = json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    target = HERE/"results.json"
    if check_only:
        if json.loads(target.read_text(encoding="utf-8")) != result:
            raise SystemExit("Stored results differ.")
    else:
        target.write_text(rendered,encoding="utf-8")
    print("1928 CLEO radial test OK",hashlib.sha256(rendered.encode()).hexdigest()[:12])
