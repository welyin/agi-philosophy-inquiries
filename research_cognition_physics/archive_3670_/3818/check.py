"""Reachability of the two electron records with physical voltage contacts of the old cell."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def electrode_columns(dev, ports):
    length = dev["cells_per_axis"]
    rows, spectrum, wave_indices = [], [], []
    for wave in itertools.product(range(length), repeat=3):
        if not any(wave):
            continue
        k = np.array(wave)*2*np.pi/length
        delta = np.exp(1j*k)-1
        curl = np.cross(delta, np.eye(3)).T
        vals, pol = np.linalg.eigh(curl.conj().T @ np.diag(1+dev["lambda"]*abs(delta)**2) @ curl)
        for branch in (1, 2):
            spectrum.append(math.sqrt(vals[branch]))
            wave_indices.append(wave)
            rows.append([pol[axis, branch].conjugate()*np.exp(-1j*k@site)/length**1.5
                         for axis, site in ports])
    return np.array(spectrum), np.array(rows), np.array(wave_indices)


def projected_variance(ports, groups, weight, tap_indices, passband, all_access_band=None):
    targets = ports[:, [0,-1]]
    residue = np.zeros((2,2))
    for j in np.unique(groups):
        mask = groups == j
        if j == all_access_band:
            continue
        desired = targets[mask]
        if passband[j] and tap_indices:
            taps = ports[mask][:,tap_indices]
            u,s,_ = np.linalg.svd(taps,full_matrices=False)
            basis = u[:,s>1e-11]
            desired = desired-basis@(basis.conj().T@desired)
        gram = desired.conj().T @ (weight[mask,None]*desired)
        assert np.max(abs(gram.imag)) < 1e-10
        residue += gram.real
    return residue


def time_filter(freq_ghz, hold, duration, step, passband):
    # U is signed link flux in phase units, V=dot U in radians/ns.
    # Reject an unknown constant voltage. The samples represent couplings
    # of a common pointer, not a classical train of projective measurements.
    omega = 2*np.pi*freq_ghz
    time = np.arange(round(duration/step)+1)*step
    ph = np.outer(omega,time)
    mat = np.vstack((-np.sin(ph), np.cos(ph), np.ones(len(time))))
    rhs = np.r_[(1-np.cos(omega*hold))*passband/omega, np.sin(omega*hold)*passband/omega,0.]
    weights,_,rank,s = np.linalg.lstsq(mat,rhs,rcond=1e-13)
    mismatch = max(abs(mat@weights-rhs))
    assert rank == len(rhs) and mismatch<1e-11
    return dict(window_ns=duration, taps=len(time), condition=round(float(s[0]/s[-1]),6),
                absolute_weight_sum_ns=round(float(abs(weights).sum()),8),
                white_noise_weight_norm_ns=round(float(np.linalg.norm(weights)),8))


def calculate():
    cfg = read(HERE/"inputs.json")
    dev, elec = (read(HERE/cfg[name]) for name in ("network","electron"))
    ports = [(p["axis"],p["r"]) for p in read(HERE/cfg["neutral_ports"])["source_and_monitors"]]
    assert "z-oriented electric link at cell (0,0,0)" in read(HERE/cfg["single_port"])["local_port"]
    dipoles = read(HERE/cfg["dipoles"])
    ports.extend([(2,[0,0,0]),(dipoles["axis"],dipoles["direct_b"])])
    assert ports[0] == (0,dipoles["direct_a"])
    spec, columns, wave_indices = electrode_columns(dev,ports)
    freq = spec*dev["f0_Hz"]
    bands, groups = np.unique(np.round(freq,2),return_inverse=True)
    assert len(groups)==430 and len(bands)==30
    z = dipoles["z"] * elec["one_e_charge_relative_to_original"]**2
    gate = read(HERE/cfg["gate"])
    hold = 500/gate["single_e_conditional_gap_MHz"]
    temp = read(HERE/cfg["gate_definition"])["thermal_K"]
    theta = 2*np.pi*freq*hold*1e-9
    weight = z/spec*(1-np.cos(theta))/np.tanh(dev["Planck_Js"]*freq/(2*dev["Boltzmann_J_per_K"]*temp))
    full = np.ones(len(bands),dtype=bool)
    cutoff = read(HERE/cfg["neutral_ports"])["cutoff_GHz"]*1e9
    # Grant the three standing-wave buffers their whole resonant subspace.
    reference = read(HERE/cfg["coherent_taps"])["modes"]["A"]
    ref_freq = max(freq[np.all(wave_indices==reference,axis=1)])
    ref_group = int(np.argmin(abs(bands-ref_freq)))
    assert abs(bands[ref_group]-ref_freq)<0.1
    options = [
        ("no_tap",[],full,None),("original_z",[3],full,None),
        ("original_x",[0],full,None),("three_old_contacts_19p5",[0,1,2],bands<=cutoff,None),
        ("three_old_contacts_full",[0,1,2],full,None),
        ("four_old_positions_full_and_three_buffers",[0,1,2,3],full,ref_group),
        ("both_true_x_19p5",[0,4],bands<=cutoff,None),
        ("both_true_x_full",[0,4],full,None)]
    out = {}
    for name,indices,passband,bonus in options:
        cov = projected_variance(columns,groups,weight,indices,passband,bonus)
        vis = np.exp(-cov.diagonal()/2)
        out[name] = dict(residual_phase_variance=np.round(cov,10).tolist(),
                         best_single_B_visibility=round(float(vis[1]),10),
                         gate_error_lower_from_B=round(float((1-vis[1])/2),10))
    assert abs(out["no_tap"]["best_single_B_visibility"]-gate["single_e_nominal_ramsey_visibility"])<1e-8
    assert out["four_old_positions_full_and_three_buffers"]["gate_error_lower_from_B"] > gate["per_gate_budget"]
    windows = [time_filter(bands*1e-9,hold,t,cfg["sample_spacing_ns"],full) for t in cfg["post_gate_windows_ns"]]
    chosen = next(row for row in windows if row["window_ns"] == cfg["chosen_post_window_ns"])
    # At the two true ports the unmeasured 20 GHz shell has ky=pi:
    # both rails' residual quadratures are opposite. The exact random
    # unitary is generated by n_A-n_B (operator norm 1).
    cov = projected_variance(columns,groups,weight,[0,4],bands<=cutoff)
    assert np.max(abs(cov-cov[0,0]*np.array([[1,-1],[-1,1]])))<1e-11
    mask = freq>cutoff
    assert np.all(wave_indices[mask,1]==dev["cells_per_axis"]//2)
    v = float(cov[0,0])
    stdev = cfg["band_limited_pointer_independent_gaussian_sd_rad"]
    pflip = -math.expm1(-stdev**2/2)/2
    noise = pflip*(2-pflip)
    rad = gate["conditional_radiation_phase_rad"]
    budget = gate["per_gate_budget"]
    error = noise + v + abs(math.sin(rad/2))
    assert error < budget
    gap_tolerance = (2*math.asin(budget-noise-v)-abs(rad))/(2*np.pi*hold*1e-9)
    # Independent coherence which is most sensitive to the missed shell.
    antisymmetric_fringe = math.exp(-2*v)
    partial_filter = time_filter(bands*1e-9,hold,cfg["chosen_post_window_ns"],cfg["sample_spacing_ns"],bands<=cutoff)
    # At zero clamp the physical transverse voltage is the conjugate
    # flux derivative. q is the SI elementary charge on these actual rails.
    q = read(HERE/cfg["original_charge"])["charge_quantum_C"]*elec["one_e_charge_relative_to_original"]
    scale = q*2*np.pi/dev["Planck_Js"]*1e-9
    return dict(modes=len(spec),bands=len(bands),hold_ns=round(hold,8),old_rwa_buffer_band_GHz=round(float(ref_freq*1e-9),8),
                full_frequency_range_GHz=np.round(bands[[0,-1]]*1e-9,7).tolist(),
                postgate_voltage_port_projections=out,causal_flux_filters=windows,
                bandwidth_limited_two_true_contacts=dict(
                    missing_frequency_bands_GHz=np.round(bands[bands>cutoff]*1e-9,6).tolist(),
                    antiparallel_rail_coherence_from_missing_shell=round(antisymmetric_fringe,10),
                    retained_fringe_01_10_with_read_noise=round(antisymmetric_fringe*math.exp(-stdev**2),10),
                    retained_fringe_00_11_with_read_noise=round(math.exp(-stdev**2),10),
                    pointer_error_rad=stdev, full_gate_distance_upper=round(error,10),
                    remaining_gap_tolerance_Hz=round(gap_tolerance,3),window_filter=partial_filter),
                bounded_waveform_error_uV_for_declared_phase_error=round(cfg["allowed_integrated_phase_error_rad"]/(scale*chosen["absolute_weight_sum_ns"])*1e6,8),
                phase_units="weights in ns, physical V in volts, multiply q/hbar x 1 ns",
                scope="thermally occupied transverse modes of the registered isotropic zero-clamp finite network; record-recovery test on a single held pulse")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check",action="store_true")
    result = calculate()
    path = HERE/"results.json"
    if parser.parse_args().check:
        assert result == read(path)
    else:
        with path.open("x",encoding="utf8",newline="\n") as f:
            f.write(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(result,ensure_ascii=False))
