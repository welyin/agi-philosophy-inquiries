"""Independent electrical D and SEM radii -> magnetic period, force and thermal harmonics."""
import argparse
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def current_pA(constants, diffusion, radius_nm, temperature, p):
    """Eq. 2, second moment thermal kernel, not the thermal factor for the amplitude."""
    e, h, kb = (constants[key] for key in ("e", "h", "kB"))
    D = diffusion * 1e-4
    L = 2 * math.pi * radius_nm * 1e-9
    thouless = h / (2 * math.pi) * math.pi**2 * D / (L**2 * kb)
    x = p*p * temperature / thouless
    a = math.sqrt(2 * math.pi**3 * x)
    nmax = max(16, math.ceil((65/a)**2))
    total = sum(n * math.exp(-a * math.sqrt(n)) for n in range(1, nmax+1))
    t = math.sqrt(nmax)
    tail = 2 * math.exp(-a*t) * (t**3/a + 3*t*t/a**2 + 6*t/a**3 + 6/a**4)
    # The monotonically decreasing tail is bounded by its integral from nmax.
    assert a*t > 2 and tail < 1e-12 * total
    g = math.pi**6 / 3 * x*x * total
    assert 0 < g < 1.000001
    return (thouless, .37 * 3 * e * D / L**2 * p**(-1.5) * math.sqrt(g) * 1e12)


def compute():
    obj = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
    c, w, limits = obj["constants"], obj["wire"], obj["limits"]
    flux = c["h"] / c["e"]
    out = []
    for v in obj["holdouts"]:
        s = obj["samples"][v["sample"]]
        r, width = s["r_nm"], s["w_nm"]
        angle = math.radians(v["angle_deg"])
        D = w["D_cm2_s"]
        T, p = v["T_K"], v["p"]
        Th, I = current_pA(c, D, r, T, p)
        measured = v["rms_pA"]
        def period(radius, pq=1):
            return 1000 * flux / (pq * math.pi * (radius*1e-9)**2 * math.sin(angle))
        b = obj["example_B_T"]
        coeff = b * math.pi * (r*1e-9)**2 * math.cos(angle)
        sensitivity = [current_pA(c, D+ds*w["width_D"], r, T*(1+ts*limits["rel_T"]), p)[1]
                       for ds, ts in itertools.product((-1,1), repeat=2)]
        out.append({"sample":v["sample"], "T_K":T, "p":p, "angle_deg":v["angle_deg"],
                    "wire_predicted_Th_K":Th, "wire_predicted_rms_pA":I,
                    "measured_pA":measured, "measured_minus_predicted_pA":measured-I,
                    "wire_D_and_temperature_four_corner_sensitivity_pA":[min(sensitivity), max(sensitivity)],
                    "sample_fitted_D_curve_not_a_prediction_pA":current_pA(c, s["D_fit_cm2_s"], r, T, p)[1],
                    "nominal_period_mT":period(r,p),
                    "one_circular_orbit_geometry_period_range_mT":[period(r+width/2,p),period(r-width/2,p)],
                    "predicted_torque_typ_Nm_per_ring_at_example_field":coeff*I*1e-12,
                    "predicted_torque_typ_Nm_array_at_example_field":coeff*I*1e-12*math.sqrt(s["N"])})
    first, second = out[:2]
    q = limits["clear_peaks_approx_frequency_fraction"]
    maxoffset = math.radians(limits["angle_estimate_deg"])
    angle_effect = {}
    for angle_deg in (6,45):
        angle = math.radians(angle_deg)
        angle_effect[str(angle_deg)] = {"angle_shift_needed_deg":math.degrees(math.asin(q*math.sin(angle)))-angle_deg,
                                       "min_fraction_for_bounded_angle":math.sin(angle-maxoffset)/math.sin(angle)}
    factor = second["wire_predicted_rms_pA"] / first["wire_predicted_rms_pA"]
    control = {"cross_harmonic_predicted_ratio":factor,
               "cross_harmonic_observed_ratio":second["measured_pA"] / first["measured_pA"],
               "p2_from_measured_p1_and_wire_ratio_pA":first["measured_pA"]*factor,
               "p2_if_same_thermal_factor_as_p1_pA":first["measured_pA"]/2**1.5,
               "angular_systematics":angle_effect,
               "radius_fraction_needed_at_fixed_angle":math.sqrt(q),
               "raw_nominal_period_ratio":limits["raw_period_approximate_mT"]/first["nominal_period_mT"],
               "signed_one_ring_current_ensemble_mean_for_uniform_independent_phases":0}
    return {"open_wire_input_and_closed_ring_holdouts":out,"controls":control}


def close(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(close(x[k],y[k]) for k in x)
    if isinstance(x,list):
        return len(x)==len(y) and all(close(a,b) for a,b in zip(x,y))
    if isinstance(x,str):
        return x==y
    return math.isclose(x,y,rel_tol=2e-12,abs_tol=1e-45)


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    action=ap.add_mutually_exclusive_group(required=True)
    action.add_argument("--check",action="store_true")
    action.add_argument("--write",action="store_true")
    args=ap.parse_args()
    data=compute()
    path=HERE/"results.json"
    if args.write:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    else:
        assert close(data,json.loads(path.read_text(encoding="utf8")))
        print("2996: seven published ring harmonics, SEM flux scale, temperature and torque checks pass.")
