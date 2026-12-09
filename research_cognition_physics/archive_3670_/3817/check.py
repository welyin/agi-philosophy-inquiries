"""Single-electron controlled phase, exact thermal mode trace and a full time-window bound."""
import argparse
import json
import math
import runpy
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def calculate():
    d=read(HERE/"inputs.json")
    prev=read(HERE/d["two_e"])
    dev=read(HERE/d["neutral"])
    old=read(HERE/d["old_two_e_result"])
    sector=read(HERE/d["e_charge"])
    hardware=read(HERE/d["comp_resources"])
    target=hardware["design_error_per_CZ"]
    charge=sector["one_e_charge_relative_to_original"]
    decompose=runpy.run_path(str(HERE/d["mode_code"]))["decompose"]
    positions=np.array(prev["positions"])
    offset=positions[2]-positions[0]
    spec,weight,aa,bb,zero=decompose(dev["cells_per_axis"],dev["lambda"],prev["axis"],offset)
    freq=spec*dev["f0_Hz"]
    z=prev["z"]*charge**2
    gap=dev["f0_Hz"]*z*zero
    assert abs(gap/(1e6*old["conditional_gap_MHz"])-charge**2)<1e-10
    g=z*aa/(2*spec)
    cross=z*weight/(2*spec)
    assert abs(gap+2*float(freq@cross)) < 1e-4
    thermal=1/np.tanh(dev["Planck_Js"]*freq/(2*dev["Boltzmann_J_per_K"]*d["thermal_K"]))
    # Group equal frequencies only for the compact grid scan; bound the frequency
    # perturbation up to the final time and compare the candidate to the full sum.
    actual_t=d["hold_window_ns"]*1e-9
    grouped,idx=np.unique(np.round(freq,decimals=2),return_inverse=True)
    coeff=np.bincount(idx,weights=g*thermal)
    omega=2*np.pi*grouped*1e-9
    rounding=2*np.pi*actual_t*np.max(abs(freq-grouped[idx]))*np.sum(g*thermal)
    assert np.allclose(aa,bb)
    first=1/(2*gap)
    def raw(t):
        phases=2*np.pi*freq*t
        vv=math.exp(-float((g*thermal)@(1-np.cos(phases))))
        rad=2*float(cross@np.sin(phases))
        phase=2*np.pi*gap*t+rad
        return vv,rad,(1-vv*abs(math.sin(phase/2)))/2
    vis,rad,initial_bound=raw(first)
    early=d["early_interval_ns"]
    early_phase=2*np.pi*abs(gap)*early*1e-9+2*np.sum(abs(cross))
    assert early_phase<np.pi
    early_bound=(1-math.sin(early_phase/2))/2
    ns=np.linspace(early,d["hold_window_ns"],math.ceil((d["hold_window_ns"]-early)/d["grid_step_ns"])+1)
    mt=1e99
    best_time=None
    for start in range(0,len(ns),4096):
        times=ns[start:start+4096]
        vv=(1-np.cos(times[:,None]*omega[None,:]))@coeff
        j=int(np.argmin(vv))
        if vv[j]<mt:mt,best_time=float(vv[j]),float(times[j])
    lipschitz=float(omega@coeff)
    worst=mt-lipschitz*(ns[1]-ns[0])/2-rounding-d["numerical_guard_on_log_visibility"]
    late_bound=-math.expm1(-worst)/2
    assert abs(-math.log(raw(best_time*1e-9)[0])-mt)<1e-8
    # Each witness uses only equatorial inputs A+ and a known computational
    # eigenstate at B. Phase calibration may remove any constant local Z.
    total_bound=min(early_bound,late_bound)
    assert total_bound>target
    old_err=read(HERE/d["static_source_uncertainty"])["work_readout_halfwidth_Hz"]
    # Gaussian QND readout of the two commuting net displacement generators.
    # The equal-time pulses have a real cross Gram matrix after pairing k,-k.
    # Correct the two measured phases without postselection of the readout.
    sigma=d["extra_quadrature_readers"]["assumed_independent_gaussian_noise_sd_rad"]
    # For parallel x links their projected modal weight is identical apart
    # from the spatial phase. Verify the full complex, frequency-resolved
    # cross inner product before discarding its imaginary part.
    lengths=dev["cells_per_axis"]
    vectors=np.array(list(np.ndindex((lengths,)*3))[1:])*(2*np.pi/lengths)
    spatial=np.repeat(np.exp(1j*(vectors@offset)),2)
    by_band=np.zeros(len(grouped),dtype=complex)
    np.add.at(by_band,idx,g*spatial)
    assert np.max(abs(by_band.imag))<1e-12
    assert np.max(abs(by_band.real-np.bincount(idx,weights=cross)))<1e-12
    phflip=-math.expm1(-sigma*sigma/2)/2
    stochastic=2*phflip-phflip*phflip
    # Test the integrated feedforward channel on every matrix unit, with a
    # separate two-reader Gaussian quadrature. An arbitrary field eigenphase
    # models a conditioned branch of the joint spectral measure.
    nodes, qw = np.polynomial.hermite.hermgauss(10)
    qw=qw/np.sqrt(np.pi)
    readings=np.sqrt(2)*sigma*nodes
    bits=np.array([[0,0],[0,1],[1,0],[1,1]])
    dephase=np.empty((4,4),complex)
    for i,state in enumerate(bits):
        for j,other in enumerate(bits):
            delta=state-other
            expected=(1-2*phflip)**int(delta@delta)
            for spectrum in [(0.,0.),(.7,-2.3)]:
                w=np.exp(1j*np.dot(delta,spectrum))
                for k in (0,1):
                    w*=np.dot(qw,np.exp(-1j*delta[k]*(spectrum[k]+readings)))
                assert abs(w-expected)<2e-13
            dephase[i,j]=w
    choi_error=np.sum(abs(np.linalg.eigvalsh((dephase-np.ones((4,4)))/4)))/2
    assert abs(choi_error-stochastic)<1e-12
    corrected=stochastic+abs(math.sin(rad/2))
    assert corrected<target
    phase_max=2*math.asin(target-stochastic)
    static_hz_remaining=(phase_max-abs(rad))/(2*np.pi*first)
    alphasq=2*g*(1-np.cos(2*np.pi*freq*first))
    recoil_hz=2*float(freq@alphasq)/(4*sigma**2)
    h=dev["Planck_Js"]
    # Variance of each generator in the original thermal preparation verifies
    # the numerical normalization against the uncorrected Ramsey experiment.
    assert abs(np.exp(-.5*(alphasq@thermal))-vis)<1e-12
    noise_quanta=2*float(alphasq.sum())/(4*sigma**2)
    return {"modes":len(spec),"distinct_frequency_groups":len(grouped),
            "single_e_conditional_gap_MHz":round(gap/1e6,9),
            "first_static_pi_time_ns":round(first*1e9,8),
            "single_e_nominal_ramsey_visibility":round(vis,9),
            "conditional_radiation_phase_rad":round(rad,9),
            "registered_time_gate_distance_lower_bound":round(initial_bound,9),
            "early_bound":round(early_bound,8),"grid_min_log_visibility_at_ns":[round(mt,9),round(best_time,5)],
            "slope_allowance_for_half_grid":round(float(lipschitz*(ns[1]-ns[0])/2),9),
            "rounding_allowance_bound":round(math.ceil(rounding*1e8)/1e8,8),
            "entire_rectangle_window_distance_lower":round(total_bound,8),
            "per_gate_budget":target,
            "additional_gaussian_QND_design":{"noise_rad":sigma,"single_qubit_phase_flip":round(phflip,10),
                "one_gate_distance_upper_with_nominal_uncorrected_radiation_phase":round(corrected,9),
                "remaining_static_gap_error_Hz_if_others_ideal":round(static_hz_remaining,4),
                "total_added_field_energy_J_quantum_limited_independent_pointers":float(format(h*recoil_hz,".11g")),
                "mean_added_total_mode_quanta":round(noise_quanta,7)},"serial_time_50_ideal_static_pi_ns":round(50*first*1e9,5),
            "worst_four_electron_work_width_to_phase_rad":round(2*np.pi*first*(4*old_err),8),
            "scope":"sudden rectangular displacement on the two calibrated physical links; fixed finite time and thermal source"}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    v=calculate()
    path=HERE/"results.json"
    if args.check:
        assert read(path)==v
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(v,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(v))
