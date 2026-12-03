"""Transfer two measured helium-4 lines and the BASE ratio to unused helium-3 lines."""
import argparse
import hashlib
import json
from decimal import Decimal as D
from pathlib import Path

HERE = Path(__file__).resolve().parent
PPB = D(10) ** 9


def response(line, basis):
    if basis == "printed_2016":
        return line["kM_2016"], line["kQ_2016"]
    return line["a23"] + line["a21"], line["beta2"]


def combine(weights, data):
    return sum((weight * data[name] for name, weight in weights.items()), D(0))


def errors(weights, sigmas):
    terms = [abs(weight * sigma) for name, weight in weights.items()
             for sigma in sigmas[name]]
    return {"max_sd_ppb_unknown_cov": sum(terms),
            "illustrative_sd_ppb_diagonal": sum(term**2 for term in terms).sqrt()}


def run(data, basis):
    lines = {row[0]: dict(zip(data["columns"], row)) for row in data["lines"]}
    b, b_sigma = data["base_ppb_proton_over_absolute_antiproton_minus_one"]
    y, sigmas, kq, k = {"BASE": b}, {"BASE": [b_sigma]}, {}, {}
    for name, line in lines.items():
        ref = line["calculated_MHz"]
        y[name] = (line["observed_MHz"] - ref) * PPB / ref
        sigmas[name] = [line[key] * PPB / ref for key in ("exp_total", "theory_error")]
        km, kq[name] = response(line, basis)
        k[name] = km + kq[name]
    high, low = "H", "L"
    gap = k[high] - k[low]
    assert gap > 2
    mass_weights = {high: 1/gap, low: -1/gap, "BASE": (kq[high]-kq[low])/gap}
    mass = combine(mass_weights, y)
    clock = y[high] + kq[high]*b - k[high]*mass
    residual_forms, rows = {}, {}
    for name in data["validation"]:
        high_fraction = (k[name] - k[low]) / gap
        low_fraction = 1 - high_fraction
        trap = high_fraction*kq[high] + low_fraction*kq[low] - kq[name]
        pred_weights = {high: high_fraction, low: low_fraction, "BASE": trap}
        pred = combine(pred_weights, y)
        assert abs(pred - (k[name]*mass + clock - kq[name]*b)) < D("1e-21")
        coeffs = {key: -w for key, w in pred_weights.items()}
        coeffs[name] = D(1)
        residual_forms[name] = coeffs
        ref = lines[name]["calculated_MHz"]
        residual = y[name] - pred
        rows[name] = {"training_weights_H_L_BASE": list(pred_weights.values()),
                      "prediction_MHz": ref*(1 + pred/PPB),
                      "residual_obs_minus_pred_ppb": residual,
                      "residual_MHz": residual*ref/PPB, **errors(coeffs, sigmas)}
    v2, v5 = data["shape_contrast"]
    diff = {name: residual_forms[v2].get(name, 0) - residual_forms[v5].get(name, 0)
            for name in [*lines, "BASE"]}
    shape = {"residual_ppb": combine(diff, y), **errors(diff, sigmas)}
    assert abs(sum(diff[name] for name in data["validation"])) == 0
    competitor_shift = data["competitor_isotope_shift_ppb"]
    # Largest intersection of the explicitly chosen one-width residual budgets
    # for a single helium-3 shift, without multiplying correlated constraints.
    lo = max(r["residual_obs_minus_pred_ppb"] - r["max_sd_ppb_unknown_cov"]
             for r in rows.values())
    hi = min(r["residual_obs_minus_pred_ppb"] + r["max_sd_ppb_unknown_cov"]
             for r in rows.values())
    assert lo < 0 < hi < competitor_shift
    only_h_mass = (y[high] + kq[high]*b)/k[high]
    only_h_pred = k[low]*only_h_mass-kq[low]*b
    return {"training_mass_offset_ppb": mass, "training_charge_offset_ppb": mass-b,
            "training_common_clock_offset_ppb": clock,
            "mass_offset_error": errors(mass_weights, sigmas),
            "two_line_mass_slope_difference": gap, "heldout": rows,
            "V2_minus_V5_cancels_extra_isotope_clock": shape,
            "common_isotope_shift_working_intersection_ppb": [lo, hi],
            "anchored_clock_H_plus_BASE_predicts_L_MHz":
                lines[low]["calculated_MHz"]*(1+only_h_pred/PPB)}


def standardize(value):
    if isinstance(value, D):
        return round(float(value), 10)
    if isinstance(value, dict):
        return {key: standardize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [standardize(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = json.loads((HERE/"inputs.json").read_text(encoding="utf-8"), parse_float=D,
                      parse_int=D)
    result = {basis: run(data, basis) for basis in ("printed_2016", "fixed_nuclei")}
    v2 = result["fixed_nuclei"]["heldout"]["V2"]
    result["V2_predicted_eV"] = v2["prediction_MHz"]*data["energy_conversion_eV_per_MHz"]
    result["constants"] = "Conditioned on printed three-body baselines in MHz."
    result_text = json.dumps(standardize(result), indent=2, ensure_ascii=False) + "\n"
    out = HERE/"results.json"
    if args.check:
        if out.read_text(encoding="utf-8") != result_text:
            raise SystemExit("stored results differ")
    else:
        with out.open("w", encoding="utf-8", newline="\n") as fp:
            fp.write(result_text)
    print("1951 OK", hashlib.sha256(result_text.encode()).hexdigest()[:12])


if __name__ == "__main__":
    main()
