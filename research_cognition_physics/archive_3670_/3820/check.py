"""Finite-window shear force and energy of a two-voltage measurement on the 3762 clamp."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def kernels(cfg, swap_transverse=False):
    dev, spring, rails, voltage, single = (read(HERE/cfg[k]) for k in ("network","shear","rails","port_model","electron"))
    sigma = read(HERE/cfg["readout"])["band_limited_pointer_independent_gaussian_sd_rad"]
    gate = read(HERE/cfg["gate"])
    t = 500/gate["single_e_conditional_gap_MHz"]
    cutoff = voltage["cutoff_GHz"]
    h, f0 = dev["Planck_Js"],dev["f0_Hz"]
    length, z, ell = dev["cells_per_axis"],spring["z0"],spring["ell_m"]
    qratio = single["one_e_charge_relative_to_original"]
    windows = cfg["mechanical_windows_ns"]
    positions = np.array([rails["direct_a"],rails["direct_b"]])
    if swap_transverse:
        positions=positions[:,[0,2,1]]
    axis = rails["axis"]
    energy = np.zeros((2,2))
    full_energy = np.zeros_like(energy)
    force = np.zeros((len(windows),2,2))
    check_instant = []
    shear = np.array([[0,1,0],[1,0,0],[0,0,0]])*spring["neutral_shear_slope"]
    def avg_exp(freq, a, b):
        return np.exp(1j*freq*(a+b)/2)*np.sinc(freq*(b-a)/(2*np.pi))
    for wave in itertools.product(range(length),repeat=3):
        if not any(wave):
            continue
        k = np.array(wave)*(2*np.pi/length)
        delta = np.exp(1j*k)-1
        curl = np.cross(delta,np.eye(3)).T
        eigen, axes = np.linalg.eigh(curl.conj().T@np.diag(1+dev["lambda"]*abs(delta)**2)@curl)
        freq = np.sqrt(eigen[1:])*f0*1e-9
        omega = 2*np.pi*freq
        modes = axes[:,1:]
        rail = modes[axis].conjugate()[:,None]*np.exp(-1j*positions@k)[None,:]/length**1.5
        # E=hf0 z0/2 (p^2 + scaled flux^2); the two quadratures
        # give 2(1-cos omega t). Harmonic and longitudinal fluxes are fixed.
        full_energy += (rail.conj().T@((1-np.cos(omega*t))[:,None]*rail)).real
        rail = rail*(freq<cutoff+1e-9)[:,None]
        energy += (rail.conj().T@((1-np.cos(omega*t))[:,None]*rail)).real
        local = modes.conj().T@shear@modes
        c = 1-np.exp(1j*omega*t)
        plus,minus = omega[:,None]+omega[None,:],omega[:,None]-omega[None,:]
        for j,(a,b) in enumerate(windows):
            average = (np.outer(c,c)*avg_exp(plus,a,b) +
                       np.outer(c,c.conjugate())*avg_exp(minus,a,b)).real/2
            force[j] += (rail.conj().T@(local*average)@rail).real
        def displacement(s):
            angle=omega*s
            p=np.cos(angle)-np.cos(angle+omega*t)
            x=np.sin(angle)-np.sin(angle+omega*t)
            return modes@(p[:,None]*rail),modes@(x[:,None]*rail)
        p,x = displacement(windows[0][0])
        check_instant.append(((p.conj().T@p+x.conj().T@x)/2).real)
    assert np.allclose(np.sum(check_instant,axis=0),energy,rtol=1e-10,atol=1e-12)
    E = energy*(h*f0*z*qratio**2)
    F = force*(-h*f0*qratio**2/(2*ell))*1e18
    minvar = 1/(4*sigma**2)
    old_full_qnd = gate["additional_gaussian_QND_design"]
    old_minvar = 1/(4*old_full_qnd["noise_rad"]**2)
    assert abs(full_energy.trace()*h*f0*z*qratio**2*old_minvar/old_full_qnd["total_added_field_energy_J_quantum_limited_independent_pointers"]-1)<1e-8
    assert np.allclose(F[:,0,0],F[:,1,1])
    assert abs(E[0,0]-E[1,1]) < 1e-12*E.max()
    return E,F,minvar


def calculate():
    cfg = read(HERE/"inputs.json")
    E,F,minvar = kernels(cfg)
    base = np.eye(2)*minvar
    energy0 = float(np.sum(E*base))
    equal_energy = energy0*cfg["equal_increment_over_minimal"]
    results = {}
    def record(C):
        joules = float(np.sum(E*C))
        actual = np.einsum('wij,ij->w',F,C)
        predicted = F[:,0,0]*joules/E[0,0]+2*(F[:,0,1]-F[:,0,0]*E[0,1]/E[0,0])*C[0,1]
        np.testing.assert_allclose(predicted,actual,atol=1e-10)
        return dict(energy_added_J=float(format(joules,'.10g')),recoil_cross_covariance=round(float(C[0,1]),7),
                    predicted_average_shear_aN=np.round(actual,7).tolist())
    results["minimum_gaussian"] = record(base)
    for label, v in (("extra_common",[1,1]),("extra_differential",[1,-1])):
        direction = np.outer(v,v)
        variance = equal_energy/np.sum(E*direction)
        results[label] = record(base+variance*direction)
        results[label]["binary_random_kick_magnitude"]=round(math.sqrt(variance),8)
    delta = np.subtract(results["extra_common"]["predicted_average_shear_aN"],results["extra_differential"]["predicted_average_shear_aN"])
    # Re-route the second x rail from the y-neighbour to the z-neighbour;
    # the xy mechanical electrode remains physically identical. Infer the
    # pointer covariance on layout y only, then predict all z windows.
    E_z,F_z,_ = kernels(cfg,swap_transverse=True)
    np.testing.assert_allclose(E_z/E[0,0],E/E[0,0],atol=1e-10)
    z_predictions = {}
    def slope(M):
        return 2*(M[:,0,1]-M[:,0,0]*E[0,1]/E[0,0])
    for name,item in results.items():
        joules=item["energy_added_J"]
        cross=(item["predicted_average_shear_aN"][0]-F[0,0,0]*joules/E[0,0])/slope(F)[0]
        predicted=F_z[:,0,0]*joules/E[0,0]+slope(F_z)*cross
        true_cross=item["recoil_cross_covariance"]
        trace=(joules-2*E_z[0,1]*true_cross)/E_z[0,0]
        direct=F_z[:,0,0]*trace+2*F_z[:,0,1]*true_cross
        np.testing.assert_allclose(predicted,direct,atol=5e-7)
        z_predictions[name]=np.round(predicted,6).tolist()
    response_gain = slope(F_z)/slope(F)[0]
    energy_coefficient=(F_z[:,0,0]-response_gain*F[0,0,0])/E[0,0]
    return dict(cross_layout=dict(predicted_z_separation_fixed_xy_clamp_aN=z_predictions,
                transfer_of_first_y_force_error=np.round(response_gain,8).tolist(),
                z_force_sensitivity_aN_per_1e_minus24_J=np.round(energy_coefficient*1e-24,8).tolist()),
                windows_ns=cfg["mechanical_windows_ns"],energy_kernel_in_table_units_per_pointer_momentum_squared=np.round(E*1e27,9).tolist(),
                energy_kernel_table_unit_J=1e-27,force_kernel_aN=np.round(F,10).tolist(),models=results,
                common_minus_differential_aN=np.round(delta,7).tolist(),
                separation_over_twice_old_force_halfwidth=np.round(abs(delta)/(2*read(HERE/cfg["shear"])["force_per_sector_halfwidth_aN"]),3).tolist(),
                trial_scope="endpoint field force on the old electric shear at matched closed clamp, averaged after the end of the coherent read; no bath heat or Newtonian exterior acceleration implied")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result=calculate()
    path=HERE/"results.json"
    if parser.parse_args().check:
        assert read(path)==result
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
