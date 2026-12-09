"""Two-species point-source fringes with physically exchanged fluorescence times."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def coefficients(p, species, time, rho=0):
    # Length in mm and time in s throughout this conditional Gaussian average.
    t = (p["release_ms"] + 2*p["T_ms"] + p[time + "_ms"]) * .001
    sx, sv = p["initial_sigma_mm"], p["sigma" + species + "_mm_s"]
    cov = rho * sx * sv
    var = sx*sx + 2*t*cov + t*t*sv*sv
    return (sx*sx + t*cov)/var, (cov + t*sv*sv)/var


def geometry(p):
    a = (p["theta1_urad"] + p["theta3_urad"]) * 1e-6
    t = p["T_ms"] / 1000
    b = a*p["release_ms"]*.001 + 2*t*(p["theta3_urad"]*1e-6 + p["omega_mrad_s"]*.001*t)
    return a, b


def slopes(p):
    a,b = geometry(p)
    return {species: {time: p["wave_rad_per_m"]/1000 * sum(i*j for i,j in zip((a,b),
                           coefficients(p, species, time))) for time in ("early","late")}
            for species in ("85","87")}


def infer_late(p, early_measured, rho87=0, rho85=0):
    a,_ = geometry(p)
    k = p["wave_rad_per_m"]/1000
    x,v = coefficients(p, "87", "early", rho87)
    b = (early_measured/k - a*x)/v
    x,v = coefficients(p, "85", "late", rho85)
    return k*(a*x+b*v)


def compute(inp):
    p, d = inp["parameters"], inp["observed"]
    f = slopes(p)
    early, observed = d["fringe87_rad_mm"], d["fringe85_rad_mm"]
    cal = infer_late(p, early)
    def limits(r):
        vals = [infer_late(p, early, a, b) for a,b in itertools.product((-r,r),repeat=2)]
        return [min(vals), max(vals)]
    lo,hi = 0.,1.
    for _ in range(55):
        mid = (lo+hi)/2
        if limits(mid)[0] > observed:
            lo=mid
        else:
            hi=mid
    uncertainties={}
    for name,sigma in inp["published_parameter_widths"].items():
        one = {**p, name:p[name]+sigma}
        two = {**p, name:p[name]-sigma}
        uncertainties[name] = (infer_late(one,early) - infer_late(two,early))/2
    shift=d["fit_anchor_shift_mm"]
    slopes_order=[f["85"]["early"]-f["87"]["late"], f["85"]["late"]-f["87"]["early"]]
    contrast=abs(d["config_extreme_average_rad"]-d["four_config_average_rad"])
    sat=p["wave_rad_per_m"]*d["earth_accel_m_s2"]*(p["T_ms"]/1000)**2
    c=inp["constants"]
    recoil={str(n):c["h_Js"]/(2*math.pi)*p["wave_rad_per_m"]*
            p["T_ms"]/(n*c["atomic_mass_unit_kg"]) for n in (85,87)}
    result={
        "independent_geometry_slopes_rad_mm":f,
        "calibrated_on_87_predict_85_rad_mm":cal,
        "measured_minus_calibrated_rad_mm":observed-cal,
        "equivalent_relative_phase_slope_factor":observed/cal,
        "calibrated_parameter_signed_half_ranges_rad_mm":uncertainties,
        "parameter_scale_rss_if_independent_rad_mm":math.sqrt(sum(x*x for x in uncertainties.values())),
        "parameter_scale_triangle_rad_mm":sum(map(abs,uncertainties.values())),
        "unmeasured_correlation_envelope_rad_mm":limits(1),
        "minimum_max_abs_correlation_at_central_values":hi,
        "predicted_origin_slopes_by_detection_order_rad_mm":slopes_order,
        "predicted_origin_change_by_order_rad":[x*shift for x in slopes_order],
        "predicted_origin_change_mean_rad":sum(slopes_order)*shift/2,
        "direct_measured_slope_predicts_origin_change_magnitude_rad":(early-observed)*shift,
        "equal_weight_cancel_odd_tolerance_for_0p01rad":.01/(2*(early-observed)*shift),
        "parity_amplitude_lower_bound_rad":contrast/3,
        "odd_sector_rms_lower_bound_rad":contrast/math.sqrt(3),
        "other_three_mean_rad":(4*d["four_config_average_rad"]-d["config_extreme_average_rad"])/3,
        "expected_imaging_angle_phase_rad":(early+observed)/2*d["in_plane_angle_rad"]*d["in_plane_centroid_offset_mm"],
        "phase_rad_per_eta":sat,"imaging_sigma_as_eta":d["published_imaging_uncertainty_rad"]/sat,
        "indistinguishable_even_offset_rad_for_eta_1e_7":sat*1e-7,
        "one_recoil_half_sequence_arm_separation_mm_using_integer_masses":recoil}
    assert limits(1)[0] < observed < limits(1)[1]
    assert abs(f["87"]["early"]-early)<.002 and abs(result["expected_imaging_angle_phase_rad"]-.009)<.001
    return result


def same(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(same(a[i],b[i]) for i in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return math.isclose(a,b,abs_tol=1e-12,rel_tol=1e-12)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=compute(json.loads((HERE/"inputs.json").read_text(encoding="utf-8")))
    path=HERE/"results.json"
    if args.check:
        if not same(data,json.loads(path.read_text(encoding="utf-8"))):
            raise SystemExit("3626 mismatch")
        print("3626 OK")
    else:
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
