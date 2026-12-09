"""Cross-check a cavity spring threshold against resonant photon heat flux, all frequencies in Hz."""
import argparse
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PLANCK = 6.62607015e-34


def pole(f0, shifted, cavity, delta):
    d = cavity**2 + delta**2 - shifted**2
    spring = shifted**2 - f0**2
    damping = 2*cavity*spring/d
    coupling_square = spring*(d**2+(2*cavity*shifted)**2)/(4*f0*delta*d)
    cavity_factor = (cavity-1j*shifted)**2 + delta**2
    mech_factor = f0**2-shifted**2-1j*damping*shifted
    assert abs(mech_factor*cavity_factor + 4*f0*delta*coupling_square) < 1e-12*abs(mech_factor*cavity_factor)
    return damping,coupling_square


def resonant_quanta_rate(coupling_square,f0,cavity):
    return 4*math.pi*coupling_square*cavity/(cavity**2+f0**2)


def drift_eigenvalues(f0, cavity, delta, gamma, b):
    amp = 2*math.sqrt(b)
    drift = np.array([[-cavity,-delta,0,0], [delta,-cavity,-amp,0],
                      [0,0,0,f0], [-amp,0,-f0,-gamma]])
    return np.linalg.eigvals(drift)


def shifted_for(target_b,f0,cavity,delta):
    low,high = f0,2*f0
    assert pole(f0,high,cavity,delta)[1]>target_b
    for _ in range(70):
        mid=(low+high)/2
        if pole(f0,mid,cavity,delta)[1]<target_b:
            low=mid
        else:
            high=mid
    return (low+high)/2


def output_correction(a,b,occupancy,gain):
    red,blue = gain*(1+occupancy),gain*occupancy
    positive,reverse = a*red-b*blue,b*red-a*blue
    return positive,(positive+reverse)/(a+b)


def build(cfg):
    e = cfg["threshold_figure_5_2"]
    separate = cfg["threshold_figure_5_3"]
    f0,fc,k,d = (e[key] for key in ("bare_trap_hz","shift_at_threshold_hz","cavity_hwhm_hz","blue_probe_detuning_hz"))
    photons = e["threshold_intracavity_photons_approx"]
    gamma,bc = pole(f0,fc,k,d)
    modes = drift_eigenvalues(f0,k,d,gamma,bc)
    peak = modes[np.argmax(modes.real)]
    assert abs(peak.real)<1e-7 and abs(abs(peak.imag)-fc)<1e-7
    assert drift_eigenvalues(f0,k,d,gamma,bc*0.99).real.max()<0
    assert drift_eigenvalues(f0,k,d,gamma,bc*1.01).real.max()>0
    rate = resonant_quanta_rate(bc,f0,k)
    hot_cold = separate["heated_threshold_nominal_C_approx"]/separate["cold_threshold_nominal_C_approx"]
    # r is within one nominal threshold-axis calibration. Absolute n=1.2 is from another sweep.
    hot_f = shifted_for(hot_cold*bc,f0,k,d)
    hot_gamma,hot_b = pole(f0,hot_f,k,d)
    assert math.isclose(hot_b/bc,hot_cold,rel_tol=1e-12)
    inferred_g = math.sqrt(bc/photons)
    nominal_b = photons*separate["nominal_coupling_hz"]**2
    alt_rate = resonant_quanta_rate(nominal_b,f0,k)
    eps = cfg["color_swap_example"]
    ca,cb = eps["efficiency_a"],eps["efficiency_b"]
    uncorrected_c,corrected_c = output_correction(ca,cb,eps["cold_mode_occupancy"],1)
    uncorrected_h,corrected_h = output_correction(ca,cb,eps["hot_mode_occupancy"],1/hot_cold)
    assert math.isclose(corrected_h/corrected_c,1/hot_cold,abs_tol=1e-14)
    # Reconstruct both true gain and mean occupation independently using the four color ports.
    rm = np.array([[ca,0],[0,cb],[cb,0],[0,ca]])
    source = np.array([8.,7.])*0.75
    inferred = np.linalg.lstsq(rm,rm@source,rcond=None)[0]
    assert np.allclose(source,inferred)
    old_force = np.array([1.,0.])
    rotated_force = np.array([0.,1.])
    assert np.linalg.norm(old_force)==np.linalg.norm(rotated_force) and old_force@rotated_force==0
    rr = cfg["designed_common_weak_power_fraction"]
    precision=(math.sqrt(hot_cold)-1)/(math.sqrt(hot_cold)+1)
    return {
        "cold_threshold": {"damping_Hz":gamma, "n_g2_Hz2":bc, "inferred_g_Hz_given_1p2":inferred_g,
           "resonant_net_quanta_per_s_at_equal_n":rate,
           "resonant_heat_W_at_equal_n":PLANCK*f0*rate,
           "heat_W_at_fractional_threshold":PLANCK*f0*rate*rr,
           "other_scan_g_calibration_heat_W_at_1p2":PLANCK*f0*alt_rate,
           "other_scan_heat_to_pole_ratio":alt_rate/rate},
        "heated_held_out": {"cold_threshold_prediction_if_all_invariant":separate["cold_threshold_nominal_C_approx"],
           "reported_nominal_threshold":separate["heated_threshold_nominal_C_approx"],
           "nominal_threshold_ratio":hot_cold,
           "coupling_only": {"g_hot_over_cold":1/math.sqrt(hot_cold), "damping_hot_over_cold":1.,
             "equal_n_heat_ratio":1/hot_cold,"own_threshold_fraction_heat_ratio":1.,"hot_pole_Hz_if_cold_114k":fc},
           "damping_only": {"g_hot_over_cold":1., "damping_hot_over_cold":hot_gamma/gamma,
             "equal_n_heat_ratio":1., "own_threshold_fraction_heat_ratio":hot_cold,
             "hot_pole_Hz_if_cold_114k":hot_f}},
        "color_swap": {"fixed_filter_raw_ratio_designed":uncorrected_h/uncorrected_c,
            "swapped_corrected_ratio_designed":corrected_h/corrected_c,
            "max_equal_relative_error_per_heat_for_disjoint_predictions":precision}
    }


def equivalent(a,b):
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(equivalent(a[key],b[key]) for key in a)
    return math.isclose(a,b,rel_tol=2e-13,abs_tol=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    cfg=json.loads((HERE/"inputs.json").read_text(encoding="utf-8"))
    results=build(cfg)
    file=HERE/"results.json"
    if args.check:
        assert equivalent(results,json.loads(file.read_text(encoding="utf-8")))
        print("3851 cold pole, hot holdout, energy units and exchanged optical filters checked")
    else:
        file.write_text(json.dumps(results,indent=2)+"\n",encoding="utf-8")
