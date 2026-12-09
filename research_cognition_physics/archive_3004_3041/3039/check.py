"""Independent joint calibration, axial mode geometry, finite-pulse recoil and energy balance."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HBAR = 1.054571817e-34
U = 1.66053906660e-27


def modes(mg, ca, single):
    ratio = mg/ca
    root = math.sqrt(ratio)
    values, vectors = np.linalg.eigh([[2, -root], [-root, 2*ratio]])
    ratio_f = np.sqrt(values)
    analytic = np.sqrt(1 + ratio + np.array([-1, 1])*math.sqrt(1 - ratio + ratio**2))
    np.testing.assert_allclose(analytic, ratio_f, rtol=3e-15)
    return single*ratio_f, vectors


def common_box(target, scales, single, scale_error):
    targets = target[:, 0]
    widths = target[:, 1]
    def window(n):
        lower = max(single-n*scale_error, float(max((targets-n*widths)/scales)))
        upper = min(single+n*scale_error, float(min((targets+n*widths)/scales)))
        return lower, upper
    lo, hi = 0., 10.
    for _ in range(65):
        mid = (lo+hi)/2
        low, high = window(mid)
        if low <= high:
            hi = mid
        else:
            lo = mid
    return {"one_printed_width_intersection": list(window(1.)),
            "min_common_width_multiplier": hi, "limiting_Mg_MHz": list(window(hi))}


def shape_from_frequencies(mg, ca, low, high):
    r = mg/ca
    y = (1+r)**2 / r * (low*high/(low**2+high**2))**2
    f = math.sqrt(1-y)
    return f/(1-f)


def read_recoil(mg, ca, frequency, vectors, cfg):
    use = cfg["new_receiver"]
    prop = math.sqrt(mg/ca)*vectors[0]*vectors[1]
    assert prop[0] > 0 and abs(sum(prop)) < 2e-14
    duration = np.array(use["read_times_us"])
    half_time = use["drive_width_us"]/2 + use["arrival_and_detection_time_error_us"]
    rows = []
    for tc in duration:
        ts = np.linspace(tc-half_time,tc+half_time,use["sample_intervals"]+1)
        angles = 2*np.pi*frequency[:, None]*ts
        p_mg = prop @ np.cos(angles)
        derivative_bound = 2*np.pi*(abs(prop) @ frequency)
        cover = derivative_bound * half_time/use["sample_intervals"]
        # Endpoints of the physical read interval and uncertain mode slopes are covered.
        freq_err = (2*np.pi * (tc+half_time) * sum(abs(prop)) * use["mode_frequency_error_MHz"])
        total = cover + freq_err + 2*use["mixing_prefactor_error"] + use["absolute_recoil_ratio_detector_and_other_error"]
        # Charge-column impulse propagator. The remaining ion momentum goes into the trap.
        ang = 2*np.pi*frequency*tc
        k_norm = np.array([[2.,-1.],[-1.,2.]])
        mass = np.array([mg,ca])
        # Dimensionless omega_single=1 and initial p_Ca=1. The force is -mg*K*x.
        scaled = frequency / cfg["mg_single_MHz_2015"][0]
        x = (vectors @ (vectors[1]*np.sin(ang)/scaled))/np.sqrt(mass*ca)
        p = np.sqrt(mass/ca)*(vectors @ (vectors[1]*np.cos(ang)))
        assert np.isclose(sum(p*p/(2*mass))+mg*x@k_norm@x/2,1/(2*ca),rtol=3e-13)
        integrated_x = (vectors @ (vectors[1]*(1-np.cos(ang))/scaled**2))/np.sqrt(mass*ca)
        support = mg*sum(integrated_x)
        assert abs(p.sum()+support-1) < 5e-14
        rows.append({"time_us":tc, "nominal_pMg_per_axial_photon":p[0],
                     "nominal_pCa":p[1], "nominal_trap_impulse":support,
                     "uncertain_absorption_time_only": [min(p_mg)-cover,max(p_mg)+cover],
                     "full_conditional_interval":[min(p_mg)-total,max(p_mg)+total]})
    return rows


def evaluate(cfg):
    mg = cfg["mg_neutral_u"] - cfg["electron_u"]
    single, s_width = cfg["mg_single_MHz_2015"]
    rates, reads, scales, observed = {}, {}, [], []
    photon_k = 2*np.pi/(cfg["laser_wavelength_nm"]*1e-9)
    for label, neutral in cfg["calcium_neutral_u"].items():
        ca = neutral - cfg["electron_u"]
        freq, vec = modes(mg,ca,single)
        obs = cfg["mixed_low_MHz_2015"][label]
        scales.append(freq[0]/single)
        observed.append(obs)
        recoil_weights = vec[1]**2
        etas = photon_k*np.sqrt(HBAR/(4*np.pi*ca*U*freq*1e6))*abs(vec[1])
        e_recoil = (HBAR*photon_k)**2/(2*ca*U)
        assert np.isclose(sum(2*np.pi*HBAR*freq*1e6*etas**2)/e_recoil,1,atol=1e-14)
        rates[label] = {"predicted_modes_MHz":freq.tolist(),"observed_minus_predicted_kHz":(obs[0]-freq[0])*1000,
                        "Ca_energy_fractions":recoil_weights.tolist(),"Ca_absorption_eta_axial":etas.tolist()}
        if label in cfg["new_receiver"]["mass_pairs"]:
            reads[label] = read_recoil(mg,ca,freq,vec,cfg)
    windows = common_box(np.array(observed),np.array(scales),single,s_width)
    assert 1.2 < windows["min_common_width_multiplier"] < 1.21
    assert reads["40"][1]["full_conditional_interval"][0] > 0
    assert reads["48"][1]["full_conditional_interval"][1] < 0
    w = cfg["wan_2014"]
    ca = cfg["calcium_neutral_u"]["40"] - cfg["electron_u"]
    few_freq, few_vec = modes(mg,ca,w["single_MHz"])
    eta = photon_k*np.sqrt(HBAR/(4*np.pi*ca*U*few_freq[0]*1e6))*abs(few_vec[1,0])
    low, high, half = w["low_MHz"], w["high_MHz"], w["frequency_printing_step_MHz"]/2
    gamma = shape_from_frequencies(mg,ca,low,high)
    bracket = [shape_from_frequencies(mg,ca,low+half,high-half),
               shape_from_frequencies(mg,ca,low-half,high+half)]
    return {"2015_single_Mg_prediction":rates, "one_Mg_calibration_for_all":windows,
            "2014_separate_apparatus_run":{"predicted_modes_MHz":few_freq.tolist(),
                "conditional_axial_eta":eta,"ideal_fixed_kicks_half_ground_departure":math.sqrt(math.log(2))/eta,
                "pair_curvature_to_trap_curvature":gamma,"printing_precision_only_curvature_bracket":bracket,
                "local_force_log_slope":2*gamma, "predicted_axial_Ca_recoil_velocity_m_per_s":HBAR*photon_k/(ca*U)},
            "finite_source_signed_Mg_momentum":reads}


def equal(x,y):
    if isinstance(x,dict):
        return x.keys()==y.keys() and all(equal(v,y[k]) for k,v in x.items())
    if isinstance(x,list):
        return len(x)==len(y) and all(equal(a,b) for a,b in zip(x,y))
    return np.isclose(x,y,rtol=5e-10,atol=1e-10)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    switches=parser.add_mutually_exclusive_group(required=True)
    switches.add_argument("--write",action="store_true")
    switches.add_argument("--check",action="store_true")
    options=parser.parse_args()
    result=evaluate(json.loads((HERE/"inputs.json").read_bytes()))
    file=HERE/"results.json"
    if options.write:
        file.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    elif not equal(result,json.loads(file.read_bytes())):
        raise AssertionError("3039 saved results mismatch")
    print("3039 OK")
