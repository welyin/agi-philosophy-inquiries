"""Identify a passive band-resolved field reset from loop interference and energy."""
import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def face_modes(d):
    spec = importlib.util.spec_from_file_location("charge_bridge", HERE/d["old_spectrum"])
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    network = read(HERE/d["network"])
    spectra = [dict(bridge.spectrum(network, d["z"], winding)[0]) for winding in (0, 1)]
    f = np.array(sorted(spectra[0]))
    u = np.array([spectra[1][freq] - spectra[0][freq] for freq in f])
    assert u.min() > -1e-12
    u = np.maximum(u, 0) * np.sinc(f*d["width_ns"])**2
    h = network["Planck_Js"]
    thermal = u/np.tanh(1e9*h*f/(2*network["Boltzmann_J_per_K"]*d["temperature_K"]))
    return f, u, thermal


def model(d):
    f, u, v = face_modes(d)
    assert math.isclose(sum(v), 0.18493, abs_tol=1e-5)
    bands = np.searchsorted(d["nominal_band_edges_GHz"], f, side="left")

    def group(x):
        return np.bincount(bands, weights=x, minlength=3)

    def rows(t):
        omega_t = 2*np.pi*f*t
        return np.array([group(v*np.cos(omega_t)), group(u*np.sin(omega_t))])

    energy = group(f*u)
    first = rows(d["cal_ns"])
    second = rows(d["hold_ns"])
    normal = np.cross(*first)
    assert np.linalg.matrix_rank(first)==2
    normal /= np.linalg.norm(normal)
    a = np.array(d["example_retained_amplitudes"])
    b = a-2*(a @ (energy*normal))/(normal @ (energy*normal))*normal
    assert np.all((b>0) & (b<1))
    assert np.allclose(first @ a, first @ b)
    assert math.isclose(energy @ a**2, energy @ b**2)

    def record(q):
        c, lag = first @ q
        ch, lh = second @ q
        def fringes(cov, phase):
            return {name:[val.real,val.imag] for name,sign in (("same",1),("opposite",-1))
                    for val in [np.exp(-sum(v)-sign*cov+1j*sign*phase)]}
        phi_max = np.arccos(q).max()
        return {"retained":q.tolist(),"C_D_at_cal":[c,lag],"C_D_at_hold":[ch,lh],
                "calibrated_fringes":fringes(c,lag),"held_fringes":fringes(ch,lh),
                "remaining_excess_E_over_h_GHz":energy @ q**2,
                "bath_excess_E_over_h_GHz":energy @ (1-q**2),
                "remaining_low_band_E_over_h_GHz":energy[0]*q[0]**2,
                "max_required_swap_rate_MHz":phi_max/(2*np.pi*d["swap_ns"])*1e3}
    records=[record(x) for x in (a,b)]
    gap=abs(second[0] @ (a-b))
    timing=2*np.pi*group(f*v).sum()*d["timing_halfwidth_ns"]
    def budget(freq_kHz):
        # Conservative sum over every band; includes only separately stated allocations.
        detuning=2*np.pi*freq_kHz*1e-6*(d["hold_ns"]+d["timing_halfwidth_ns"])*v.sum()
        return [timing+detuning+abs(second[0]@q)*d["relative_z_error"]+
                d["C_all_remaining_error"] for q in (a,b)]
    broad=budget(d["prior_frequency_kHz"])
    narrow=budget(d["proposed_frequency_kHz"])
    assert sum(narrow)<gap
    low_gap=abs(records[0]["remaining_low_band_E_over_h_GHz"]-
                records[1]["remaining_low_band_E_over_h_GHz"])
    assert low_gap>2*d["low_E_read_halfwidth_GHz"]
    # Direct interpolation after a low-band measurement. The energy error is
    # expressed on the nominal energy scale, including calibration of that scale.
    coeff = np.linalg.solve(np.vstack([first, [1.,0.,0.]]).T, second[0])
    response_error = (timing+2*np.pi*d["proposed_frequency_kHz"]*1e-6*
                      (d["hold_ns"]+d["timing_halfwidth_ns"])*sum(v)
                      + d["relative_z_error"]*np.abs(second[0]).sum()
                      + d["C_all_remaining_error"])
    intervals = []
    for q in (a,b):
        e = energy[0]*q[0]**2
        spread = d["low_E_read_halfwidth_GHz"]
        low = math.sqrt(max(0.,e-spread)/energy[0])
        high = min(1.,math.sqrt((e+spread)/energy[0]))
        intercept = coeff[:2] @ (first @ q)
        spread_cd = np.abs(coeff[:2]).sum()*d["cal_cd_effective_halfwidth"]
        ends = sorted([coeff[2]*low,coeff[2]*high])
        intervals.append([intercept+ends[0]-spread_cd-response_error,
                          intercept+ends[1]+spread_cd+response_error])
    assert intervals[0][0]>intervals[1][1]
    return {"coefficient_C1_D1_low_amplitude":coeff.tolist(),
            "fully_propagated_C_hold_boxes":intervals,
            "gap_with_calibration_and_holdout_errors":intervals[0][0]-intervals[1][1],
            "band_full_E_over_h_GHz":energy.tolist(),"v_filtered":sum(v),
            "calibration_rows":first.tolist(),"holdout_rows":second.tolist(),
            "records":records,"C_hold_gap":gap,
            "C_gap_after_conservative_prior_budget":gap-sum(broad),
            "C_gap_after_proposed_budget":gap-sum(narrow),
            "C_halfwidths_with_proposed_frequency":narrow,
            "low_energy_gap_after_error_GHz":low_gap-2*d["low_E_read_halfwidth_GHz"],
            "one_hop_probability_upper_in_pulse":math.sin(2*math.pi*
                d["old_hop_GHz"]*d["width_ns"])**2}


def compare(a,b):
    if isinstance(b, dict):
        assert set(a)==set(b)
        for k in b: compare(a[k],b[k])
    elif isinstance(b,list):
        assert len(a)==len(b)
        for x,y in zip(a,b): compare(x,y)
    else: assert math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-11),(a,b)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    actual=model(read(HERE/"inputs.json"))
    if args.check:
        compare(actual,read(HERE/"results.json"))
        print("3913 two reset spectra, full-band covariance, retained energy and holdouts OK")
    else:
        print(json.dumps(actual,indent=2))
