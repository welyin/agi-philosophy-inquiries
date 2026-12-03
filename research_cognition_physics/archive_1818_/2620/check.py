"""Parity-odd interference, finite angular cells and an independent recoil channel."""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def kinematic_factor(x, energy, mass):
    return 1-x/(2*mass*energy)-x/(4*energy**2)


def dot(p, values):
    return math.fsum(pi*vi for pi, vi in zip(p, values))


def score_pair(a, polarization):
    # Separate detected electrons of the same narrow setting. h=+1/-1.
    return math.fsum(
        (s*t/polarization**2)*(1+s*polarization*a)*(1+t*polarization*a)/4
        for s in (-1, 1) for t in (-1, 1))


def evaluate(data):
    he = data["electron_helium"]
    scales = data["physical_scale"]
    x, ee = he["Q2_GeV2"], he["E_GeV"]
    en, m = scales["KDAR_GeV"], scales["helium_nuclear_mass_GeV"]
    pv = he["A_ppm"]*1e-6
    err = math.hypot(he["stat_ppm"], he["systematic_ppm"])*1e-6
    pol = he["polarization"]
    t = x/(2*m)
    k_e, k_n = kinematic_factor(x,ee,m), kinematic_factor(x,en,m)
    ratio = k_n/k_e
    threshold = (t+math.sqrt(t*t+x))/2
    assert scales["mu_DAR_endpoint_GeV"] < threshold < en
    signed = (he["plate_out_corrected_ppm"]-he["plate_in_corrected_ppm"])/2
    even = (he["plate_out_corrected_ppm"]+he["plate_in_corrected_ppm"])/2
    s = data["two_cell_model"]
    xs, p, mean, h = s["x_GeV2"], s["EM_weights"], s["mean_A_ppm"], s["amplitude_ppm"]
    assert p == [0.5, 0.5]
    r = [kinematic_factor(y,en,m)/kinematic_factor(y,ee,m) for y in xs]
    ts = [1000*y/(2*m) for y in xs]
    parallel = [1000*y*(1/m+1/en)/2 for y in xs]
    optimal = -mean*(r[0]-r[1])/sum(r)
    lower = mean**2/dot(p,[1/v for v in r])
    records = []
    for offset in [optimal, optimal+h, optimal-h]:
        aa = [mean+offset, mean-offset]
        assert math.isclose(dot(p,aa),mean)
        rate = dot(p,[w*a*a for w,a in zip(r,aa)])
        yields = [dot(p,[w*a*a*v for w,a,v in zip(r,aa,z)]) for z in (ts,parallel)]
        local2 = [score_pair(v*1e-6,pol) for v in aa]
        pair = dot(p,[ri*si for ri,si in zip(r,local2)])
        assert abs(pair-rate*1e-12) < 4e-16
        weighted_pv = dot(p,[q*a for q,a in zip(r,aa)])/dot(p,r)
        missing = dot(p,[w*(a-weighted_pv)**2 for w,a in zip(r,aa)])
        assert math.isclose(rate, dot(p,r)*weighted_pv**2+missing)
        records.append({"A_ppm":aa,"nu_rate_per_EM_times_1e12":rate,
                        "nu_mean_recoil_MeV":yields[0]/rate,
                        "nu_mean_longitudinal_momentum_MeV_per_c":yields[1]/rate,
                        "unresolved_rate_loss_weighted_two_cells_times_1e12":missing})
    assert math.isclose(records[0]["nu_rate_per_EM_times_1e12"], lower)
    assert math.isclose(records[1]["nu_rate_per_EM_times_1e12"], records[2]["nu_rate_per_EM_times_1e12"])
    rel = data["ideal_single_bin_precision"]
    samples = math.ceil((1/pol**2-pv**2)/(pv**2*(rel**2/(math.sqrt(1+rel**2)+1))))
    old = data["earlier_helium"]
    scale = old["Q2_GeV2"]/x
    pred_old = he["A_ppm"]*scale
    return {"cross_setting_helium":{"constant_weak_to_em_ratio_prediction_ppm":pred_old,
               "measured_minus_prediction_ppm":old["A_ppm"]-pred_old,
               "independent_stat_error_ppm":math.hypot(old["stat_ppm"],scale*he["stat_ppm"]),
               "syst_error_range_unsigned_covariance_ppm":[abs(old["systematic_ppm"]-scale*he["systematic_ppm"]),
                                                        old["systematic_ppm"]+scale*he["systematic_ppm"]]},
            "physical_helium":{"plate_odd_even_ppm":[signed,even],
               "A_sigma_quadrature_ppm":err*1e6,"same_energy_point_ratio":pv*pv,
               "point_ratio_delta_method_se":2*pv*err,"point_ratio_image_of_A_plus_minus_one_sigma":[(pv-err)**2,(pv+err)**2],
               "uncorrected_finite_sample_square_bias_if_gaussian":err**2},
            "conditional_KDAR_holdout":{"electron_K":k_e,"neutrino_K":k_n,
               "threshold_GeV":threshold,"recoil_MeV":1000*t,"longitudinal_p_MeV_per_c":1000*(t+x/(2*en)),
               "neutrino_angle_deg":math.degrees(math.acos(1-x/(2*en*(en-t)))),
               "point_rate_relative_to_2p75GeV_EM":ratio*pv*pv},
            "two_cell_design":{"kinematic_reweight":r,"sharp_lower_bound_times_1e12":lower,
               "profiles_lower_plus_minus":records,
               "counterexample_mean_recoil_separation_MeV":abs(records[1]["nu_mean_recoil_MeV"]-records[2]["nu_mean_recoil_MeV"])},
            "sampling":{"ideal_electron_events_per_independent_half":samples,
                        "total_is_twice_that":2*samples}}


def normalized(item):
    if isinstance(item, dict):
        return {k:normalized(v) for k,v in item.items()}
    if isinstance(item,list):
        return [normalized(v) for v in item]
    return float(f"{item:.12g}") if isinstance(item,float) else item


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = normalized(evaluate(json.loads((HERE/"inputs.json").read_text(encoding="utf-8-sig"))))
    output = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True)+"\n"
    path = HERE/"results.json"
    if args.check:
        if path.read_text(encoding="utf-8-sig") != output:
            raise SystemExit("2620 result mismatch")
    else:
        path.write_bytes(output.encode())
    print("2620",hashlib.sha256(output.encode()).hexdigest()[:12])
