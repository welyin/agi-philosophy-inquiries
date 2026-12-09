from pathlib import Path
import argparse
import json
import math
import numpy as np

HERE = Path(__file__).resolve().parent
I = json.loads((HERE/"inputs.json").read_text(encoding="utf8"))
EXP = json.loads((HERE/I["gravity_inputs"]).read_text(encoding="utf8"))
GRESULT = json.loads((HERE/I["gravity_results"]).read_text(encoding="utf8"))


def ray(peak,angle,tilt,width):
    projection = peak * math.cos(math.radians(angle-tilt))
    a = projection/width
    s = math.hypot(1,a)
    q = (s-1)/(s+1)
    ratio = -2*q
    variance = 2*(1-q*q)
    theta = 2*np.pi*np.arange(16384)/16384
    weight = 1/(1+(a*np.cos(theta))**2)
    stat = 2*np.cos(2*theta)
    assert abs(np.average(stat,weights=weight)-ratio) < 1e-12
    assert abs(np.average((stat-ratio)**2,weights=weight)-variance)<1e-12
    # A second setting at positive known detuning resolves projection sign.
    d = width
    at_positive = 1/(1+((d-projection)/width)**2)
    at_negative = 1/(1+((d+projection)/width)**2)
    return {"projected_velocity_mm_s":projection,"relative_mean_line_area_at_fixed_tuning":1/s,
            "normalized_second_cosine":ratio,"event_score_variance":variance,
            "signed_halfcycle_peak_difference_detuned":at_positive-at_negative}


def invert_unsigned(ratio,width):
    q = -ratio/2
    return 2*width*math.sqrt(q)/(1-q)


def compute():
    data = I["nuclear_calibration"]
    plan = I["design"]
    c = I["c_m_s"]
    energy = data["gold_line_keV"]*1000*I["e_J_eV"]
    width = data["natural_fwhm_mm_s"]
    tau = I["h_J_s"]/(2*np.pi) / (energy*(width/1000)/c)
    half_ns = 1e9*math.log(2)*tau
    err = half_ns*data["natural_fwhm_unc_mm_s"]/width
    peak = 2*np.pi*EXP["f_Hz"]*EXP["drive_peak_m"]*1000
    angles = plan["inclinations_deg"]
    w = plan["effective_hwhm_mm_s"]
    def pair(tilt):
        return [ray(peak,t,tilt,w) for t in angles]
    zero = pair(0)
    tilted = pair(.5)
    delta = tilted[1]["normalized_second_cosine"]-tilted[0]["normalized_second_cosine"]
    variance = sum(x["event_score_variance"] for x in tilted)
    n = math.ceil(9*variance / delta**2)
    proj = np.array([invert_unsigned(r["normalized_second_cosine"],w) for r in tilted])
    mat = [[math.sin(math.radians(t)),math.cos(math.radians(t))] for t in angles]
    x,z = np.linalg.solve(mat,proj)
    assert abs(math.degrees(math.atan2(x,z))-.5)<1e-10
    assert abs(math.hypot(x,z)-peak)<1e-10
    pred_norm=[(half_ns-v)/math.hypot(err,se)
               for v,se in [I["heldout_lifetimes_ns"][k] for k in ("Au_in_Pt","Au_in_solution")]]
    # A vertical motion with unequal effective widths produces exactly
    # the two tilted, equal-width, line-center phase distributions.
    fake_width = [w * zero[i]["projected_velocity_mm_s"] / proj[i] for i in range(2)]
    for i,t in enumerate(angles):
        assert abs(ray(peak,t,0,fake_width[i])["normalized_second_cosine"] -
                   tilted[i]["normalized_second_cosine"]) < 1e-12
    return {"lifetime":{"single_nucleus_energy_fwhm_eV": energy/I["e_J_eV"]*(width/1000)/c,
                        "half_life_from_line_ns":half_ns,"propagated_width_only_ns":err,
                        "standardized_prediction_minus_timing_Pt_solution":pred_norm},
            "source_motion":{"peak_speed_mm_s":peak,"rays_zero_tilt":zero,"rays_in_plane_half_degree":tilted,
                             "signed_difference_ratios":delta,"widths_mimicking_tilt_mm_s":fake_width,
                             "false_width_ratio":fake_width[0]/fake_width[1],"recover_xz_mm_s":list((x,z)),
                             "ideal_tagged_events_per_ray_for_3std_mean_difference":n,
                             "geometric_force_fractional_change_cos_tilt_only":1-math.cos(math.radians(.5)),
                             "axial_force_change_cos_tilt_only_aN":GRESULT["axial_fit_calibration_aN"]*(1-math.cos(math.radians(.5)))},
            "probe_budget":{"momentum_per_fully_absorbed_photon_kg_m_s":energy/c,
                            "effective_rate_imbalance_amplitude_per_s_at_budget":
                            plan["ray_imbalance_budget_aN"]*1e-18*c/energy,
                            "power_if_all_absorbed_locally_nW":energy*plan["effective_absorption_rate_per_s"]*1e9,
                            "conditional_radiative_branch":1/(1+data["internal_conversion_coefficient"])}}


def agrees(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(agrees(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return len(a)==len(b) and all(agrees(v,w) for v,w in zip(a,b))
    return math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-13)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    data=compute()
    path=HERE/"results.json"
    if args.check:
        assert agrees(data,json.loads(path.read_text(encoding="utf8")))
    else:
        path.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
    print("3843 lifetime and signed projections, exposure and probe momentum checked")
