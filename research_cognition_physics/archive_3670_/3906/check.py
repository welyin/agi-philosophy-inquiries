"""Finite incoming microwave wavepacket on a coherently pumped YIG fixture."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(filename):
    return json.loads((HERE/filename).read_text(encoding="utf-8"))


def adj(matrix):
    return matrix.conj().T


def gramian(dynamics, coupling, duration):
    # Integral exp(A s) B B^dagger exp(A^dagger s) ds, including all phases.
    rates, vec = np.linalg.eig(dynamics)
    inv = np.linalg.inv(vec)
    modes = inv @ coupling
    rates2 = rates[:,None] + rates.conj()[None,:]
    scale = np.expm1(rates2*duration)/rates2
    gram = vec @ (scale * np.outer(modes,modes.conj())) @ adj(vec)
    return (gram + adj(gram))/2


def transfer(dynamics, duration):
    rates, vec = np.linalg.eig(dynamics)
    return (vec*np.exp(rates*duration)) @ np.linalg.inv(vec)


def nthermal(frequency, temperature, h, k):
    arg = h*frequency/(k*temperature)
    return 0.0 if arg > 740 else 1/math.expm1(arg)


def fmt(value):
    return float(f"{value:.9g}")


def solve(cfg):
    old, constants = read(cfg["prior"]), read(cfg["base"])
    tau = 2*math.pi
    h, k = constants["planck_Js"], constants["kB_J_K"]
    ma, ca, me = [tau*old[key] for key in (
        "magnon_linewidth_over_2pi_Hz","cavity_linewidth_over_2pi_Hz","mechanical_linewidth_over_2pi_Hz")]
    ga = tau*old["cavity_magnon_coupling_over_2pi_Hz"]
    om = tau*old["mechanical_freq_Hz"]
    k1 = tau*cfg["lower_drive_port_linewidth_Hz"]
    delta = math.sqrt(om**2-4*ga**2)
    da, dm = (om-delta)/2, (om+delta)/2
    drive_hz = cfg["bare_cavity_Hz"]-da/tau
    # Pump on the lower lossless hybrid frequency; actual damping kept in A0.
    a0 = -1j*np.array([[da,ga],[ga,dm]]) - np.diag([ca,ma])/2
    port = np.array([math.sqrt(k1),0])
    drive_energy = h*drive_hz
    cw = math.sqrt(cfg["pump_cw_W"]/drive_energy)
    target = np.linalg.solve(-a0,port*cw)
    fill_gram = gramian(a0,port,cfg["pump_fill_s"])
    dual = np.linalg.solve(fill_gram,target)
    prep_energy = drive_energy*np.vdot(target,dual).real
    # e^(A0 t) is a contraction, so this upper bounds the pointwise drive.
    peak_bound = drive_energy*k1*np.vdot(dual,dual).real
    assert peak_bound < cfg["nominal_peak_power_W"]
    assert np.linalg.norm(fill_gram@dual-target)/np.linalg.norm(target) < 1e-12
    g = tau*cfg["g0_over_2pi_Hz"]*target[1]
    a = -1j*np.array([[da-om,ga,0],[ga,dm-om,g.conjugate()],[0,g,0]])
    a -= np.diag([ca,ma,me])/2
    T = cfg["gate_s"]
    E = transfer(a,T)
    weights = np.array([gramian(a,v,T)[2,2].real for v in np.eye(3)])
    initial = np.vdot(E[2],E[2]).real
    assert abs(initial + np.dot(weights,[ca,ma,me])-1) < 1e-10
    eta = k1*weights[0]
    bath_weight = me*weights[2]
    # Independently integrate the amplitude for a flat, normalized wavepacket.
    flat = math.sqrt(k1/T)*np.linalg.solve(a,E-np.eye(3))[2,0]
    # A realizable finite mode bank with envelopes zero at both ends. Integrate
    # each sine against the complex kernel, including all coherent beating.
    rates, right = np.linalg.eig(a)
    weights_ba = right[2, :] * np.linalg.inv(right)[:, 0]
    m_count = cfg["smooth_envelope_mode_count"]
    overlaps = []
    for mode in range(1, m_count + 1):
        freq = math.pi*mode/T
        rp, rm = rates + 1j*freq, rates - 1j*freq
        integ = (np.expm1(rp*T)/rp - np.expm1(rm*T)/rm)/(2j)
        overlaps.append((-1)**(mode+1)*math.sqrt(2*k1/T)*np.dot(weights_ba,integ))
    overlaps = np.array(overlaps)
    eta_smooth = np.vdot(overlaps,overlaps).real
    envelope = overlaps.conjugate()/math.sqrt(eta_smooth)
    eta_one = abs(overlaps[0])**2
    assert abs(abs(np.dot(overlaps,envelope))**2-eta_smooth) < 1e-12
    assert eta_one < eta_smooth <= eta
    cold_n = nthermal(om/tau,cfg["cold_bath_K"],h,k)
    # Coarse occupancy bound for all microwave reservoirs: exp(200) is already
    # much smaller in inverse than the precision shown.
    assert h*old["frequency_input_lower_bound_Hz"]/(k*cfg["cold_bath_K"]) > 200
    n_rf_bound = 1/math.expm1(200)
    noise_upper = cold_n*(initial+bath_weight) + n_rf_bound
    hot_n = nthermal(om/tau,cfg["warm_sink_K"],h,k)
    hot_lower = hot_n*bath_weight
    noise_lower = cold_n*bath_weight
    assert eta_one < noise_lower <= noise_upper < eta_smooth
    bell_eigen_upper = (noise_upper-eta_smooth)/(2*(1+noise_upper)**2)
    assert hot_lower > eta > noise_upper and 0 < abs(flat)**2 < eta < 1
    # Once the resonant carrier has been prepared, record power dissipated in
    # the magnetic carrier mode, for the full constant-drive write period.
    magnetic_power = drive_energy*ma*abs(target[1])**2
    internal_cavity_loss = ca - tau*sum(old["input_ports_linewidths_over_2pi_Hz"])
    wall_power = drive_energy*internal_cavity_loss*abs(target[0])**2
    local_heat = magnetic_power*T
    min_refrigerator_work = local_heat*(cfg["warm_sink_K"]/cfg["cold_bath_K"]-1)
    return {
        "pump_frequency_Hz":fmt(drive_hz),
        "sideband_input_center_Hz":fmt(drive_hz+om/tau),
        "peak_power_upper_bound_for_carrier_prep_W":fmt(peak_bound),
        "prep_energy_J":fmt(prep_energy),
        "steady_pump_energy_over_gate_J":fmt(cfg["pump_cw_W"]*T),
        "linearized_coupling_over_2pi_Hz":fmt(abs(g)/tau),
        "magnetic_carrier_occupation":fmt(abs(target[1])**2),
        "incoming_photon_energy_J":fmt(h*(drive_hz+om/tau)),
        "bare_phonon_energy_J":fmt(h*om/tau),
        "shape_contrast_extra_phonon_count_for_one_input":fmt(eta_smooth-eta_one),
        "shape_contrast_extra_bare_mechanical_energy_J":fmt(h*(om/tau)*(eta_smooth-eta_one)),
        "one_conversion_carrier_energy_difference_J":fmt(h*drive_hz),
        "optimal_temporal_input_efficiency":fmt(eta),
        "flat_temporal_input_efficiency":fmt(abs(flat)**2),
        "finite_smooth_bank_efficiency":fmt(eta_smooth),
        "first_sine_pulse_efficiency":fmt(eta_one),
        "cold_noise_lower":fmt(noise_lower),
        "smooth_pulse_upper_RMS_baseband_bandwidth_Hz":fmt(m_count/(2*T)),
        "matched_sine_coeff_real_imag": [[fmt(c.real),fmt(c.imag)] for c in envelope],
        "mechanical_bath_weight":fmt(bath_weight),
        "initial_state_total_weight":fmt(initial),
        "cold_bath_occupation":fmt(cold_n),
        "cold_noise_upper":fmt(noise_upper),
        "single_rail_bell_partial_transpose_eigenvalue_upper":fmt(bell_eigen_upper),
        "same_plant_warm_noise_lower":fmt(hot_lower),
        "bath_temperature_K_at_which_constructive_noise_upper_equals_eta_ignoring_negligible_RF":fmt(
            h*(om/tau)/(k*math.log1p((initial+bath_weight)/eta_smooth))),
        "power_leaving_coherent_magnon_carrier_W":fmt(magnetic_power),
        "power_leaving_carrier_via_internal_cavity_loss_W":fmt(wall_power),
        "carnot_min_work_if_both_losses_are_cold_J":fmt((magnetic_power+wall_power)*T*(cfg["warm_sink_K"]/cfg["cold_bath_K"]-1)),
        "heat_if_full_carrier_loss_deposited_at_cold_bath_J":fmt(local_heat),
        "carnot_min_work_if_full_loss_deposited_at_cold_bath_J":fmt(min_refrigerator_work),
        "status":"conditional_finite_wavepacket_with_assumed_cold_parameters_no_experimental_transfer_claim",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    opts=parser.parse_args()
    result=solve(read("inputs.json"))
    if opts.check:
        assert json.loads((HERE/"results.json").read_text(encoding="utf-8")) == result
        print("3906 finite carrier reachability, pulse and thermal endpoint verified")
    else:
        print(json.dumps(result,indent=2))
