"""Solar-period differential clock transfer and an offline raw-data sensitivity check."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
UPPER = np.triu_indices(5)


def reduce_archive(path, raw):
    content = path.read_bytes()
    if hashlib.md5(content).hexdigest() != raw["md5"]:
        raise ValueError("Archive differs from the authors' release")
    by_chain = {"H_maser": [], "optical_microwave": []}
    days = {chain: set() for chain in by_chain}
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".dat"):
                continue
            chain = "optical_microwave" if "-USO/" in name else "H_maser"
            table = np.loadtxt(io.BytesIO(archive.read(name)), ndmin=2)
            valid = table[table[:, 2] > 0]
            if valid.size:
                days[chain].add(Path(name).name[:10])
                by_chain[chain].append(valid)
    output = {}
    for chain, parts in by_chain.items():
        t, y, flag = np.concatenate(parts).T
        years = (t-raw["perihelion_2022_utc_mjd"])/raw["period_days"]
        phase = 2*np.pi*years
        design = np.column_stack([np.ones_like(t), np.cos(phase), np.sin(phase), years, y*1e16])
        known = {"bins": len(t), "file_dates": len(days[chain]), "first_MJD": float(min(t)),
                 "last_MJD": float(max(t)), "flag_sum": round(float(sum(flag)), 8)}
        for weight_name, weights in (("equal", np.ones_like(t)), ("flag", flag)):
            gram = design.T @ (weights[:, None] * design)
            known[weight_name] = [round(float(v), 8) for v in gram[UPPER]]
        output[chain] = known
    return output


def fit(aggregates, columns, weights="equal", offsets=False, selected=None):
    # If offsets differ, append an indicator for the optical-microwave chain.
    dim = len(columns)+int(offsets)
    gram, rhs = np.zeros((dim, dim)), np.zeros(dim)
    for chain, group in aggregates.items():
        if selected and selected != chain:
            continue
        full = np.zeros((5,5))
        full[UPPER] = group[weights]
        full[(UPPER[1], UPPER[0])] = group[weights]
        sub = columns + ([0] if offsets else [])
        active = np.ones(dim)
        if offsets and chain == "H_maser":
            active[-1] = 0
        gram += full[np.ix_(sub, sub)] * np.outer(active, active)
        rhs += full[sub, 4] * active
    answer = np.linalg.solve(gram, rhs)
    # No white-noise standard errors are assigned to serially correlated clock bins.
    return {"cos_in_1e_minus16": answer[1], "design_condition_number": math.sqrt(np.linalg.cond(gram))}


def calculate(config):
    ion, neutral, usa = config["PTB"], config["Italian_holdout"], config["US_overlap_check"]
    k = config["K_alpha_reduced"]
    r = (k["neutral_Yb"]-k["E3"])/(k["E3"]-k["E2"])
    a, da = ion["E3_over_E2"]
    b, db = ion["E3_over_Cs"]
    prediction = b+r*a
    max_width = db+abs(r)*da
    conv_micro = 1e-12/config["annual_potential_semirange_over_c2"]
    observed, observed_err = neutral["Yb_over_Cs"]
    q = config["sensitivity_rectangle_widths"]
    residual = observed-prediction
    width = q*(max_width+observed_err)
    other, other_err = usa["Yb_over_PSFS"]
    neutral_box = [max(observed-q*observed_err, other-q*other_err),
                   min(observed+q*observed_err, other+q*other_err)]
    competitor = config["neutral_only_competitor_differential_coefficient"] / 1e-6 / conv_micro
    raw = config["raw"]["aggregates"]
    result = {
        "transport_multiplier": r, "prediction_fractional_1e_minus18": prediction,
        "prediction_solar_coefficient_in_micro": prediction*conv_micro,
        "standard_uncertainty_range_if_only_marginals_known": [abs(db-abs(r)*da), max_width],
        "independence_hypothesis_standard_uncertainty": math.hypot(db, r*da),
        "neutral_unique_coefficient_two_width_rectangle_micro":
            [(residual-width)*conv_micro, (residual+width)*conv_micro],
        "two_neutral_labs_common_Cs_realization_conditional_rectangle_micro":
            [(neutral_box[0]-prediction-q*max_width)*conv_micro,
             (neutral_box[1]-prediction+q*max_width)*conv_micro],
        "extra_halfwidth_in_two_width_box_if_ratio_K_error_0p05": (abs(a)+q*da)*0.05,
        "four_micro_competitor_central_amplitude": prediction+competitor,
        "four_micro_competitor_two_width_separation_fractional_1e_minus18":
            abs(prediction+competitor-observed)-width,
        "US_overlap_observed_minus_prediction_fractional_1e_minus18": usa["Yb_over_PSFS"][0]-prediction,
        "finer_primary_precision_needed_for_2_width_sign_if_other_components_exact": abs(prediction)/2,
        "raw_italy": {
            "valid_bin_count": sum(v["bins"] for v in raw.values()),
            "one_offset_equal_bins": fit(raw, [0,1]),
            "two_offsets_equal_bins": fit(raw, [0,1], offsets=True),
            "two_offsets_flag_weight": fit(raw, [0,1], "flag", offsets=True),
            "two_offsets_equal_bins_free_quadrature": fit(raw, [0,1,2], offsets=True),
            "two_offsets_equal_bins_free_drift": fit(raw, [0,1,3], offsets=True),
            "H_maser_only": fit(raw, [0,1], selected="H_maser"),
            "optical_microwave_only": fit(raw,[0,1], selected="optical_microwave")}}
    assert result["four_micro_competitor_two_width_separation_fractional_1e_minus18"] > 0
    assert raw["H_maser"]["last_MJD"] > raw["optical_microwave"]["last_MJD"]
    assert min(v["first_MJD"] for v in raw.values()) > max(ion["E3_over_E2_MJD"]+ion["E3_over_Cs_MJD"])
    return result


def tidy(obj):
    if isinstance(obj, dict):
        return {k: tidy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [tidy(v) for v in obj]
    return round(float(obj), 8)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write", action="store_true")
    action.add_argument("--check", action="store_true")
    action.add_argument("--import-source", type=Path, metavar="ORIGINAL_ZIP")
    action.add_argument("--check-source", type=Path, metavar="ORIGINAL_ZIP")
    args = parser.parse_args()
    inp, out = HERE/"inputs.json", HERE/"results.json"
    data = read(inp)
    if args.import_source or args.check_source:
        reduced = reduce_archive(args.import_source or args.check_source, data["raw"])
        if args.import_source:
            data["raw"]["aggregates"] = reduced
            write(inp, data)
        else:
            for chain, rows in reduced.items():
                for k, value in rows.items():
                    np.testing.assert_allclose(value, data["raw"]["aggregates"][chain][k], atol=5e-7, rtol=1e-12)
            print("3004: original INRiM ZIP and raw moments verified")
    else:
        result = tidy(calculate(data))
        if args.write:
            write(out, result)
        else:
            if result != read(out):
                raise SystemExit("3004 stored results differ")
            print("3004: two ion fits, later neutral clock, error boxes and raw-data checks verified")
