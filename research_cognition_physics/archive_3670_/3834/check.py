"""BASE campaign-table holdouts and conservative annual-template identification."""
import argparse
import json
import math
from datetime import date
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def r6(x):
    return round(float(x), 6)


def annual_template(day, orbit):
    mean = 2 * math.pi * day / orbit["period_days"]
    e = orbit["eccentricity"]
    ecc = mean
    for _ in range(7):
        ecc -= (ecc-e*math.sin(ecc)-mean)/(1-e*math.cos(ecc))
    phi = orbit["GM_solar_m3_s2"] / (orbit["semimajor_m"]*orbit["c_m_s"]**2)
    return 3e12*phi*(1/(1-e*math.cos(ecc))-1)


def exposure_interval(row, orbit, reference):
    epoch = date.fromisoformat(orbit["perihelion_anchor"])
    pad = orbit["perihelion_timing_envelope_days"]
    start = (date.fromisoformat(row[1])-epoch).days-pad
    end = (date.fromisoformat(row[2])-epoch).days+pad
    half = orbit["period_days"]/2
    times = [start,end] + [j*half for j in range(math.ceil(start/half),math.floor(end/half)+1)]
    values = [reference*annual_template(day,orbit) for day in times]
    return min(values),max(values)


def seasonal_range(y, errors, x, groups):
    # One free intercept in each group. Intersect all pairs of intercept intervals for
    # separately positive/negative gamma; rows may have any allowed convex exposure.
    limits = []
    for sign in (-1,1):
        xsign = [sorted([sign*a,sign*b]) for a,b in x]
        low, high = 0., math.inf
        for i,yi in enumerate(y):
            for j,yj in enumerate(y):
                if groups[i] != groups[j]:
                    continue
                slope = xsign[j][0] - xsign[i][1]
                rhs = yj+errors[j]-yi+errors[i]
                if slope > 0:
                    high = min(high,rhs/slope)
                elif slope < 0:
                    low = max(low,rhs/slope)
                else:
                    assert rhs >= 0
        assert 0 <= low <= high and low < 1.e-12
        limits.append(None if math.isinf(high) else r6(sign*high))
    return limits


def chrono(rows, training, held):
    y = np.array([z[9] for z in rows])
    stat = np.array([z[6] for z in rows])
    system = np.array([z[8] for z in rows])
    weights = np.zeros(len(rows))
    w = 1/stat[training]**2
    weights[training] = w/w.sum()
    model = weights@y
    holdout = {}
    for j in held:
        a = -weights.copy()
        a[j] += 1
        resid = a @ y
        sigma_ind = np.linalg.norm(a*stat)
        sig_terms = abs(a)*system
        smax = np.sum(sig_terms)
        smin = max(0.,2*np.max(sig_terms)-smax)
        lo,hi = math.hypot(sigma_ind,smin),math.hypot(sigma_ind,smax)
        holdout[rows[j][0]] = {"held_out_observation_ppt":y[j],"observed_minus_prediction_ppt":r6(resid),
            "contrast_se_stat_only_ppt":r6(sigma_ind),"contrast_se_unknown_systematic_correlations_ppt":[r6(lo),r6(hi)],
            "absolute_standardised_residual_range":[r6(abs(resid)/hi),r6(abs(resid)/lo)]}
    return {"training_statistical_weights":[r6(weights[i]) for i in training],
            "old_sb_prediction_relative_to_common_reference_ppt":r6(model),"new_configurations":holdout}


def calculate(data):
    rows = data["rows"]
    r0 = data["H_over_p_mass_reference"]
    for row in rows:
        assert abs(row[5]-row[7]-row[9]) < .021
        assert abs((float(row[4])-r0)*1e12-row[9]) < 1
        # The supplement prints corrections and several row uncertainties rounded independently.
        assert abs(math.hypot(row[6],row[8])-row[10]) < .31
    count = sum(row[3] for row in rows)
    assert count == 24187
    o = data["orbit"]
    windows = [exposure_interval(row,o,r0) for row in rows]
    bounds = {name:seasonal_range([r[9] for r in rows],[r[10] for r in rows],windows,groups)
              for name,groups in data["grouped_intercepts"].items()}
    e = o["eccentricity"]
    response = 3e12*o["GM_solar_m3_s2"]/(o["semimajor_m"]*o["c_m_s"]**2)
    pp = response * 2*e/(1-e*e)
    covered = pp*o["paper_span_fraction"]*o["paper_annual_limit"]
    sensitivities = list(data["temperature_sensitivities_fractional_ppt_K"].values())
    central_diff = [r6(rows[j][9]-rows[i][9]) for i,j in [(0,1),(2,3)]]
    rank_shared = int(np.linalg.matrix_rank([[1,s] for s in sensitivities]))
    rank_free = int(np.linalg.matrix_rank([[1,sensitivities[0],0],[1,0,sensitivities[1]]]))
    return {"acquired_counts":count,"chronological_configuration_holdout":chrono(rows,data["old_training_indices"],data["holdout_indices"]),
            "old_and_rebuilt_spring_minus_winter_ppt":central_diff,
            "collective_data_summary":{"groups_partial_identification_at_one_printed_uncertainty":bounds,
                "solar_template_absolute_ratio_ppt_per_unit_anomaly_by_campaign":[[r6(l),r6(h)] for l,h in windows]},
            "solar_template_scale":{"full_year_fractional_peak_to_peak_ppt_at_unit_anomaly":r6(pp),
                "covered_fractional_peak_to_peak_ppt_at_published_0.030":r6(covered),
                "differential_axial_temperature_K_to_mimic_covered_range":[r6(covered/abs(s)) for s in sensitivities],
                "two_sensitivity_matrix_rank_shared_thermal_amplitude":rank_shared,
                "rank_with_two_distinct_unobserved_thermal_amplitudes":rank_free,
                "thermal_null_direction_per_unit_common_fractional_ppt":[1]+[r6(-1/s) for s in sensitivities]},
            "absolute_potential_scale":{"16_ppt_divided_by_3Phi_over_c2":float(f"{16e-12/(3*o['absolute_potential_over_c2']):.8g}")}}


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    result=calculate(read(HERE/"inputs.json"))
    path=HERE/"results.json"
    if args.check:
        assert result==read(path)
        print("3834: campaign holdout and seasonal envelope verified")
    else:
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
