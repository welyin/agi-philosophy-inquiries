"""BEST calorimetry and inner-zone normalization, followed by outer-zone predictions."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def spatial_bounds(q_high, mass_ratio, path_ratio):
    uniform_contrast = mass_ratio/path_ratio
    # Fraction is defined within the inner signal, prior to extrapolation.
    return {
        "uniform_over_point_contrast": uniform_contrast,
        "max_uniform_fraction_with_point_remainder": (q_high-1)/(uniform_contrast-1),
        "max_uniform_fraction_with_arbitrary_positive_remainder": q_high/uniform_contrast,
        "min_inner_outer_mean_rate_per_atom_ratio": uniform_contrast/q_high,
    }


def run(data):
    src = data["source"]
    geometry = data["geometry_and_shared_reference"]
    measurements = data["rates"]
    rows = data["outer_extractions"]["rows_PRC_tables_II_XI_XIII"]
    ri, ro = measurements["inner_outer_per_day"]
    (ei_lo, _), (_, eo_hi) = measurements["PRC_total_minus_plus_per_day"]
    li, lo = geometry["effective_lengths_m"]
    mi, mo = geometry["irradiated_Ga_masses_kg"]
    dmi, dmo = geometry["mass_widths_kg"]
    dli, dlo = geometry["length_width_m"]
    ratio = lo/li
    forecast = ri*ratio
    activity = src["activity_MCi"]*1e6*src["Bq_per_Ci"]
    heat = activity*src["deposited_keV_per_decay"]*1000*src["J_per_eV"]
    lines = src["lines_keV_and_branching"]
    assert abs(sum(b for _,b in lines)-1) < 1e-12
    weighted_energy = sum(en*branch for en,branch in lines)
    strength = geometry["Ga71_atoms_per_m3"]*geometry["Bahcall_source_averaged_m2"]
    baseline = [activity*strength*l*86400 for l in (li,lo)]
    assert all(abs(pred/published-1)<0.0021 for pred,published in
               zip(baseline,geometry["printed_expected_per_day"]))
    bounds = {}
    for name in ("PRC", "PRL"):
        q, dq = measurements[name+"_outer_inner_normalized"]
        for widths in (1,2):
            bounds[name+f"_{widths}_width"] = spatial_bounds(q+widths*dq,mo/mi,ratio)
    # No covariance assumption: project the entire two-marginal-width box.
    raw_upper = (ro+2*eo_hi)/(ri-2*ei_lo)
    min_mass_ratio = (mo-2*dmo)/(mi+2*dmi)
    min_path_ratio = (lo-2*dlo)/(li+2*dli)
    conservative = (raw_upper-min_path_ratio)/(min_mass_ratio-min_path_ratio)
    assert min_path_ratio < raw_upper < min_mass_ratio

    lc = math.log(2)/src["calorimetric_half_life_d"]
    lg = math.log(2)/src["Ge_half_life_d_used_by_experiment"]
    out = []
    corrections = []
    for start,end,sat,effk,effl,count,fitted,lower,upper in rows:
        window = end-start
        drop = math.exp(-lc*(start-src["reference_day_2019"]))
        decaying_integral = (math.exp(-lc*window)-math.exp(-lg*window))/(lg-lc)
        constant_integral = -math.expm1(-lg*window)/lg
        assert abs(lg*decaying_integral-sat) < 0.0001
        eff = (effk+effl)/sat
        exposure_eff_d = decaying_integral*drop*eff
        predicted_count = forecast*exposure_eff_d
        # Validate published live efficiencies, epochs and denominators together.
        reconstructed = fitted*exposure_eff_d
        assert abs(count-reconstructed) < 0.7
        corrections.append(decaying_integral/constant_integral)
        out.append({
            "start_predicted_atoms_per_day": forecast*drop,
            "exposure_d": window, "predicted_source_events_K_plus_L": predicted_count,
            "fitted_source_events_K_plus_L": count,
            "rebuilt_source_events_from_published_run_fit": reconstructed,
            "reference_rate_own_stat_interval_contains_fixed_forecast":
                fitted-lower <= forecast <= fitted+upper,
        })
    measured_K = data["outer_extractions"]["first_last_K_only_start_rates_minus_plus"]
    constant_intervals = [[(rate-2*low)*c,(rate+2*high)*c]
                          for (rate,low,high),c in zip(measured_K,(corrections[0],corrections[-1]))]
    assert constant_intervals[0][0]>constant_intervals[1][1]
    qraw = ro/forecast
    def witness(qhi, p_ratio):
        f = (qhi-1)/(p_ratio-1)
        return f*p_ratio + 1-f
    assert abs(witness(1.13,(mo/mi)/ratio)-1.13)<1e-12
    return {
        "activity_Bq": activity, "deposited_W": heat,
        "conditional_emitted_neutrino_power_W": activity*weighted_energy*1000*src["J_per_eV"],
        "mean_neutrino_energy_keV": weighted_energy,
        "uncalibrated_SI_reference_rates_per_day": baseline,
        "path_ratio":ratio, "inner_calibration_factor_vs_printed":ri/geometry["printed_expected_per_day"][0],
        "outer_predicted_per_day":forecast,"outer_measured_per_day":ro,
        "outer_over_trained_prediction":qraw,"uniform_outer_predicted_per_day":ri*mo/mi,
        "mixture_sharp_bounds_given_working_windows":bounds,
        "two_width_marginal_full_box": {
            "raw_outer_inner_upper":raw_upper,
            "lower_mass_ratio":min_mass_ratio,"lower_point_ratio":min_path_ratio,
            "uniform_fraction_upper_with_point":conservative,
            "uniform_fraction_upper_any_positive":raw_upper/min_mass_ratio,
        },
        "exposure_holdouts":out,
        "sum_predicted_run_source_events":sum(row["predicted_source_events_K_plus_L"] for row in out),
        "sum_separate_run_fitted_source_events":sum(row["fitted_source_events_K_plus_L"] for row in out),
        "first_last_constant_rate_K_peak_two_stat_width_boxes":constant_intervals,
        "free_common_normalization_times_fast_averaged_survival": [ri/69.4, 2*(1-ri/69.4)]
    }


def rounded(obj):
    if isinstance(obj,float):
        return float(format(obj,".12g"))
    if isinstance(obj,list):
        return [rounded(x) for x in obj]
    if isinstance(obj,dict):
        return {k:rounded(v) for k,v in obj.items()}
    return obj


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=run(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    encoded=json.dumps(rounded(result),indent=2,ensure_ascii=False)+"\n"
    target=HERE/"results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=encoded:
            raise SystemExit("1997 results mismatch")
    else:
        target.write_text(encoded,encoding="utf-8")
    print("1997",hashlib.sha256(encoded.encode()).hexdigest()[:12])
