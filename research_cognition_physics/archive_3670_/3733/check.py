"""Salt PMT to helium NCD yield. No combined solar-flux estimate is used."""
import argparse
import json
import math
from datetime import date
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def ranked_exposure(period, orbit):
    """Optimize an unknown live mask in an inclusive calendar interval."""
    begin, end = [date.fromisoformat(period[k]) for k in ("begin", "end")]
    origin = date.fromisoformat(orbit["perihelion_reference"])
    e = orbit["eccentricity"]
    year = orbit["period_days"]
    steps = orbit["cells_per_day"]
    count = ((end - begin).days + 1) * steps
    t = (begin - origin).days + (np.arange(count) + 0.5) / steps
    mean = 2 * np.pi * t / year
    anomaly = mean.copy()
    for _ in range(5):
        anomaly -= (anomaly - e * np.sin(anomaly) - mean) / (1 - e * np.cos(anomaly))
    kernel = np.sort((1 - e * np.cos(anomaly)) ** -2)
    slots = period["days"] * steps
    whole = int(slots)
    frac = slots - whole
    assert 0 < whole < count
    def take(order):
        return float((order[:whole].sum() + frac * order[whole]) / slots)
    lipschitz = 2 * e * (2 * np.pi / year) / (1 - e)**4
    margin = lipschitz * (0.5 / steps + orbit["perihelion_offset_days_allowance"])
    return [take(kernel) - margin, take(kernel[::-1]) + margin]


def compute(data):
    s, h = data["salt"], data["helium"]
    norm = data["normalization"]
    rate = (h["days"] / s["days"]) * h["capture"] * h["counting"] / s["capture"]
    predicted = s["nc"] * rate * norm["nominal_target_ratio"] * norm["central_exposure_ratio"]
    b = np.asarray(list(data["backgrounds_mean_down_up"].values()))
    bg = float(b[:, 0].sum())
    total = predicted + bg + norm["central_net_unlisted_solar_events"]
    obs = h["held_total"]
    orbit = data["orbit"]
    g_s, g_h = (ranked_exposure(p, orbit) for p in (s, h))
    g_ratio = [g_h[0]/g_s[1], g_h[1]/g_s[0]]
    e = orbit["eccentricity"]
    g_any = ((1+e)/(1-e))**2
    salt_stat = s["nc_stat"] * rate
    thirds = [predicted*h["capture_sigma"]/h["capture"], predicted*h["counting_sigma"]/h["counting"]]
    days = predicted * math.hypot(s["days_sigma"]/s["days"], h["days_sigma"]/h["days"])
    packed = [predicted*i for i in s["systematic_flux_down_up"]]
    b_l2 = np.linalg.norm(b[:, 1:], axis=0).tolist()
    b_l1 = b[:,1:].sum(axis=0).tolist()
    conditional_width = [math.hypot(salt_stat, packed[i], *thirds, days, b_l2[i], h["held_sigma"])
                         for i in range(2)]
    # Algebraic rank witness; these rows are illustrative positive effective kernels.
    rows = np.array([[1., 2., 4.], [1., 1.5, 3.5]])
    null = np.cross(*rows)
    a = np.ones(3) + 0.25 * null
    c = np.ones(3) - 0.25 * null
    assert min(a.min(), c.min()) > 0 and np.allclose(rows@a, rows@c)
    assert b.shape == (7, 3) and g_ratio[0] < 1 < g_ratio[1]
    return {
        "salt_to_helium_gain":rate, "solar_central":predicted, "neutron_background_prior":bg,
        "full_predicted":total, "held_total":obs, "held_solar_after_background":obs-bg,
        "observed_minus_predicted":obs-total,"target_times_exposure_ratio_to_match":(obs-bg)/predicted,
        "separate_salt_cut_folding_alternative_solar":predicted/(1-s["cuts_loss_alternative"]),
        "separate_salt_cut_folding_shift":predicted*s["cuts_loss_alternative"]/(1-s["cuts_loss_alternative"]),
        "orbital_global_ratio_bounds":[1/g_any,g_any], "salt_calendar_mean_factor_bounds":g_s,
        "helium_calendar_mean_factor_bounds":g_h,"conditional_calendar_ratio_bounds":g_ratio,
        "calendar_full_count_bounds":[bg+predicted*g for g in g_ratio],
        "conditional_width_counts":{"salt_stat":salt_stat,"packed_salt_syst":packed,"NCD_calibration_parts":thirds,
                                    "live_days":days,"background_independent_rss":b_l2,
                                    "background_arbitrary_corr_upper":b_l1,"held_pulsefit":h["held_sigma"],
                                    "residual_zero_covariance_RSS":conditional_width},
        "salt_asymmetry_stat_sys_rss":{k:math.hypot(row[1],row[2]) for k,row in data["asymmetry_central_stat_sys"].items()},
        "positive_three_bin_example":{"kernels":rows.tolist(),"sources":[a.tolist(),c.tolist()],
                                       "matching_yields":(rows@a).tolist(),"different_totals":[float(sum(a)),float(sum(c))]}
    }


def round_floats(value):
    if isinstance(value, float):
        return round(value, 8)
    if isinstance(value, dict):
        return {k:round_floats(v) for k,v in value.items()}
    if isinstance(value, list):
        return [round_floats(v) for v in value]
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = round_floats(compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))))
    target = HERE/"results.json"
    if args.check:
        if output != json.loads(target.read_text(encoding="utf-8")):
            raise SystemExit("Saved 3733 results differ")
        print("3733 main: OK")
    else:
        target.write_text(json.dumps(output,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
