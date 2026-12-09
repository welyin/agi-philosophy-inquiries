"""A same-epoch Ramsey phase holdout from individual detector and monitor counts."""

import argparse
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def fit_holdout(rows, ids, allow_sine=True, monitor=False):
    angle = np.deg2rad([row[5] for row in rows])
    design = np.column_stack((np.ones(len(rows)), np.cos(angle)))
    if allow_sine:
        design = np.column_stack((design, np.sin(angle)))
    mask = np.array([row[1] in ids for row in rows])
    exposure = np.array([row[2] for row in rows])
    counts = np.array([row[3] for row in rows])
    mon = np.array([row[4] for row in rows])
    if monitor:
        rate = 1e6*counts/mon
        variance = rate**2*(1/counts + 1/mon)
    else:
        rate = 1000*counts/exposure
        variance = rate**2/counts
    train = design[mask]
    fit_cov = np.linalg.inv((train.T/variance[mask])@train)
    coeff = fit_cov@(train.T @ (rate[mask]/variance[mask]))
    test = design[~mask]
    cov = np.diag(variance[~mask])+test@fit_cov@test.T
    predictions = test@coeff
    delta = rate[~mask]-predictions
    standardized = delta / np.sqrt(np.diag(cov))
    out = {"coeff":coeff.tolist(),"holdout_chi2": float(delta @ np.linalg.solve(cov,delta)),
           "holdout_df":int(len(delta)), "holdouts":[]}
    for row, obs, pred, z, width in zip([r for r in rows if r[1] not in ids], rate[~mask],
                                        predictions, standardized, np.sqrt(np.diag(cov))):
        out["holdouts"].append({"id":row[1],"rate":obs,"predicted_rate":pred,
                                "residual_sd":width,"standardized_residual":z})
    if len(ids) == 4 and len(coeff) == 3:
        phase = angle[mask]
        # All weight components are determined by measured phase prior to rates.
        weight = np.linalg.svd(train.T,full_matrices=True)[2][-1]
        weight = weight / (weight @ np.cos(2*phase))
        assert np.max(np.abs(weight@train)) < 1e-12
        projection = weight@rate[mask]
        sigma = np.sqrt((weight**2) @ variance[mask])
        out["four_phase_quadrature"] = {
            "weights":weight.tolist(),"quadrature":projection,"sigma":sigma,
            "sine_second_harmonic_leakage":weight@np.sin(2*phase),
            "two_standard_error_interval":[projection-2*sigma,projection+2*sigma]}
    return out


def evaluate(p):
    rows = p["rows"]
    data = {i: [row for row in rows if row[0] == i] for i in (3,5,7)}
    assert {i: len(v) for i,v in data.items()} == {3:8,5:4,7:6}
    assert len(set(x[1] for x in rows)) == 18
    out = {"first_epoch": fit_holdout(data[3],p["training_first_period"]),
           "third_epoch": fit_holdout(data[7],p["training_third_period"]),
           "middle_centered_cosine_raw": fit_holdout(data[5],["4.366","4.372"],False),
           "middle_centered_cosine_monitor_sensitivity": fit_holdout(data[5],["4.366","4.372"],False,True)}
    # Bound on transition probability per particle, for a fixed resonant
    # two-level pulse on either arm: |delta P| <= sum_i |delta theta_i|/2.
    ref = p["amplitude_bound"]
    factor = (0.5*ref["pulse_length_m"]*ref["mass_kg"]*ref["gravity_m_s2"]
              /(ref["min_velocity_m_s"]*ref["h_J_s"]*ref["frequency_Hz"]))
    bounds = [(factor*1e-3*(abs(row[6]-ref["reference_v2_mm_s"])
                           +abs(row[7]-ref["reference_v4_mm_s"])),row[1]) for row in rows]
    out["max_vibration_probability_bias_vs_reference_for_allowed_neutron"] = max(bounds)
    out["repeated_run_in_baseline_and_phase_tables"] = "4.396"
    out["example_4_366_4_377_monitor_Hz"] = [row[4]/row[2] for row in data[5][:3]]
    return out


def round_for_json(obj):
    if isinstance(obj,dict):
        return {k:round_for_json(v) for k,v in obj.items()}
    if isinstance(obj,(list,tuple)):
        return [round_for_json(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return round(float(obj),8)
    return obj


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=json.loads((HERE/"independent_inputs.json").read_text(encoding="utf-8"))
    result=round_for_json(evaluate(data))
    dest=HERE/"independent_results.json"
    if args.check:
        assert json.loads(dest.read_text(encoding="utf-8")) == result
        print("3883 same-epoch phase holdouts verified")
    else:
        dest.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
