"""Retrospective spin-resolved momentum check, Kroeze PRL 123, 160404."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
settings = json.loads((HERE / "inputs.json").read_text(encoding="utf-8"))


def short_pulse(theta, scalar_phase=0., grid_size=256):
    """Uniform incident atoms, sudden pulse, in-phase fixed Raman field."""
    y = 2*math.pi*np.arange(grid_size)/grid_size
    cy = np.cos(y)
    common = np.exp(-1j*scalar_phase*cy**2)
    up = np.fft.fft(-1j*common*np.sin(theta*cy))/grid_size
    down = np.fft.fft(common*np.cos(theta*cy))/grid_size
    total_up = float(np.sum(abs(up)**2))
    outer_up = float(abs(up[1])**2+abs(up[-1])**2)
    outer_down = float(abs(down[2])**2+abs(down[-2])**2)
    assert abs(total_up+np.sum(abs(down)**2)-1)<1e-12
    assert np.sum(abs(up[::2])**2)+np.sum(abs(down[1::2])**2)<1e-23
    return {"total_up":total_up,"up_ky_plusminus1":outer_up,
            "down_ky_plusminus2":outer_down,"down_zero":float(abs(down[0])**2)}


def pulse_at_up_population(target):
    # On theta in [0,pi/2], sin(theta cos y)^2 is pointwise nondecreasing.
    lo, hi = 0., math.pi/2
    assert 0 < target < short_pulse(hi)["total_up"]
    for _ in range(55):
        mid = (lo+hi)/2
        if short_pulse(mid)["total_up"]<target:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def optical_paths(steps, mirror):
    # Counterpropagating pump emission channels, with equal-size wavevectors.
    paths=[("down",0,0)]
    for _ in range(steps):
        paths=[("up" if spin=="down" else "down", x+mirror*(1 if spin=="down" else -1),y+sgn)
               for spin,x,y in paths for sgn in (-1,1)]
    return sorted(set(paths))


def run():
    p=settings
    h=p["planck_Js"]
    lam=p["approximate_wavelength_nm"]*1e-9
    M=p["Rb87_mass_kg"]
    recoil=h/lam
    Er_Hz=recoil**2/(2*M*h)
    theta=pulse_at_up_population(p["designed_total_up_population"])
    base=short_pulse(theta)
    control=short_pulse(theta,p["designed_independent_scalar_phase"])
    assert all(abs(v-short_pulse(theta,grid_size=512)[k])<1e-12 for k,v in base.items())
    assert abs(base["total_up"]-control["total_up"])<1e-12
    assert control["down_ky_plusminus2"]>base["down_ky_plusminus2"]
    assert sorted([list(row[1:]) for row in optical_paths(1,1)])==sorted(p["figure3_reported_up_peaks_in_kr"])
    assert sorted([list(row[1:]) for row in optical_paths(2,1) if row[2]])==sorted(p["figure3_reported_outer_down_peaks_in_kr"])
    assert optical_paths(1,1)==[("up",1,-1),("up",1,1)]
    assert optical_paths(2,1)==[("down",0,-2),("down",0,0),("down",0,2)]
    # Fourier polynomial e^(ikx)cos(ky) times e^(-ikx)cos(ky) at two flips.
    grid=2*math.pi*np.arange(16)/16
    X,Y=np.meshgrid(grid,grid,indexing="ij")
    mode=np.exp(1j*X)*np.cos(Y)
    for steps, product in ((1,mode),(2,mode*mode.conj())):
        spec=np.fft.fft2(product)/product.size
        kin={tuple((i+8)%16-8 for i in ij) for ij in np.argwhere(abs(spec)>1e-10)}
        assert kin=={(x,y) for _,x,y in optical_paths(steps,1)}
    meas,sm=p["threshold_microwave_kHz"]
    calc,sc=p["threshold_author_theory_kHz"]
    n=p["figure3_inferred_photons"][0]
    same,diff=p["figure4_phase_same_opposite"]
    return {"published_peak_comparison":"contains reported support only; article supplies no per-peak centroid or standard error",
            "new_conditional_pulse_theta":theta,"new_held_out_populations_if_pure_Raman":base,
            "new_populations_with_test_scalar_phase":control,
            "example_kinetic_phase_2Er_for_published_2p2Er_pulse":2*theta/p["figure3_inferred_Omega_over_Er"][0],
            "one_flip_spin_and_xy_in_hbar_k":optical_paths(1,1),
            "two_flip_spin_and_xy_in_hbar_k":optical_paths(2,1),
            "future_reversed_both_pumps_one_flip":optical_paths(1,-1),
            "future_reversed_both_pumps_two_flips":optical_paths(2,-1),
            "nominal_780nm_recoil_kg_m_s":recoil,"nominal_recoil_velocity_mm_s":1000*recoil/M,
            "nominal_Er_over_h_Hz":Er_Hz,"first_flip_kinetic_over_h_Hz":2*Er_Hz,
            "outer_second_kinetic_over_h_Hz":4*Er_Hz,
            "two_pump_emissions_residual_delta_k_over_k_magnitude":
                2*p["hyperfine_plus_Zeeman_GHz"]*1e9*lam/p["c_m_s"],
            "author_threshold_measured_over_predicted":meas/calc,
            "author_threshold_fractional_residual":(meas-calc)/calc,
            "threshold_residual_in_reported_measured_widths":(meas-calc)/sm,
            "conditional_zero_covariance_combined_width_kHz":math.hypot(sm,sc),
            "phase_same_fraction":same/(same+diff),
            "inferred_field_sqrt_n":math.sqrt(n),
            "mean_source_calibration_not_held_out":n}


def round_numbers(z):
    if isinstance(z, dict):
        return {k:round_numbers(v) for k,v in z.items()}
    if isinstance(z,(list,tuple)):
        return [round_numbers(v) for v in z]
    return float(format(z,".10g")) if isinstance(z,(float,np.floating)) else z


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    output=json.dumps(round_numbers(run()),ensure_ascii=False,indent=2)+"\n"
    target=HERE/"results.json"
    if args.check:
        if target.read_text(encoding="utf-8")!=output:
            raise SystemExit("Frozen calculation differs.")
        print("3852 main results match")
    else:
        target.write_text(output,encoding="utf-8")
