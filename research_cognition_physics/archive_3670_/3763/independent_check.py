"""A two-load isospectral contact tested by real work statistics and a separate coherent cycle."""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def link_weights(dev, z):
    length = dev["cells_per_axis"]
    freq, weights = [], []
    for m in itertools.product(range(length), repeat=3):
        if not any(m):
            continue
        diff = np.exp(2j*np.pi*np.array(m)/length)-1
        curl = np.cross(diff,np.eye(3)).T
        k = curl.conj().T @ np.diag(1 + dev["lambda"]*abs(diff)**2) @ curl
        vals, vecs = np.linalg.eigh(k)
        for j in [1,2]:
            root = math.sqrt(vals[j])
            freq.append(dev["f0_Hz"]*root)
            weights.append(z*abs(vecs[1,j])**2/(2*length**3*root))
    assert len(freq)==430
    return np.array(freq), np.array(weights)


def sector_distributions(f, temp, h, kb):
    energies = np.array([0.0,f])
    weights = np.exp(-h*energies/(kb*temp))
    weights /= weights.sum()
    # H/h in Hz, same spectrum for loading and unloading. eigh columns are eigenstates.
    x = np.array([[0.,1.],[1.,0.]])
    h_on = f*(np.eye(2)-x)/2
    vals, rotated = np.linalg.eigh(h_on)
    np.testing.assert_allclose(vals, energies,atol=1e-6)
    prob = np.abs(rotated.T)**2 * weights
    work = vals[:,None] - energies[None,:]
    np.testing.assert_allclose(np.sum(prob*np.exp(-h*work/(kb*temp))), 1)
    return weights, prob, work, rotated


def rounded(obj):
    if isinstance(obj,dict):
        return {k: rounded(v) for k,v in obj.items()}
    if isinstance(obj,list):
        return [rounded(v) for v in obj]
    if isinstance(obj,(float,np.floating)):
        return round(float(obj),10)
    return obj


def finite_battery_overlap(weights, rotated, f, t):
    # Spin 0/1, finite battery n=0,1,2. In a load step H changes basis;
    # use that basis for the outgoing spin index and account for every energy shift in n.
    index = lambda i,n: 3*i+n
    q = np.eye(6, dtype=complex)
    for total in [1,2]:
        subspace = [index(i, total-i) for i in [0,1]]
        q[np.ix_(subspace,subspace)] = rotated.T
    total_energy = np.diag([i+n for i in [0,1] for n in range(3)])
    np.testing.assert_allclose(q.conj().T @ q,np.eye(6),atol=1e-14)
    np.testing.assert_allclose(total_energy@q,q@total_energy,atol=1e-14)
    # Free battery phase needs explicit handling. Cancel it on the registered
    # hold (phase-stabilised work source); uncompensated identical total
    # evolution on either arm is tested below as a second admissible model.
    hold = np.diag([np.exp(-2j*math.pi*f*t*i) for i in [0,1] for _ in range(3)])
    energy_hold = np.diag(np.exp(-2j*math.pi*f*t*np.diag(total_energy)))
    rho = np.diag([weight if n==1 else 0 for weight in weights for n in range(3)])
    controlled_overlap = np.trace(hold.conj().T@q.conj().T@hold@q@rho)
    autonomous_overlap = np.trace(energy_hold.conj().T@q.conj().T@energy_hold@q@rho)
    assert abs(autonomous_overlap-1)<1e-13
    return controlled_overlap


def compute():
    cfg = read(HERE/"independent_inputs.json")
    dev, prior = read(HERE/cfg["device"]), read(HERE/cfg["work_bit"])
    f = prior["marker_gap_Hz"]
    h, kb = dev["Planck_Js"], dev["Boltzmann_J_per_K"]
    freq, w = link_weights(dev,cfg["z"])
    samples = [cfg["primary_characteristic_time_ns"]*1e-9,1/(4*f),1/(2*f)]
    assert cfg["angle_active_deg"]==90
    rows = []
    for T in cfg["hot_cold_K"]:
        weights, prob, work, rotated = sector_distributions(f,T,h,kb)
        coth = 1/np.tanh(h*freq/(2*kb*T))
        m = weights[0]-weights[1]
        r = {"temperature_K":T,"occupation_ground_excited":weights.tolist(),
             "work_extra_distribution_minus_zero_plus":[prob[0,1],np.trace(prob),prob[1,0]],
             "sudden_mean_extra_work_over_h_MHz":float(np.sum(prob*work))/1e6,
             "delay_checks":[]}
        for t in samples:
            factor = np.sum(prob*np.exp(-2j*np.pi*work*t))
            d = math.pi*f*t
            np.testing.assert_allclose(factor,math.cos(d)**2-1j*m*math.cos(d)*math.sin(d),atol=2e-14)
            free_evolution = np.diag([1,np.exp(-2j*d)])
            pulse = rotated@free_evolution@rotated.T
            rho = np.diag(weights)
            overlap = np.trace(free_evolution.conj().T@pulse@rho)
            np.testing.assert_allclose(factor,overlap,atol=2e-14)
            np.testing.assert_allclose(factor,finite_battery_overlap(weights,rotated,f,t),atol=2e-14)
            energy_increase = f*((pulse@rho@pulse.conj().T)[1,1].real-weights[1])
            np.testing.assert_allclose(energy_increase,f*m*math.sin(d)**2,rtol=1e-9,atol=1e-6)
            base_visibility=math.exp(-float(w@(coth*(1-np.cos(2*np.pi*freq*t)))))
            sig = cfg["illustrative_energy_sigma_over_h_MHz"]*1e6
            # Sigma applies to the final reconstructed work W per shot.
            resolution = math.exp(-0.5*(2*math.pi*sig*t)**2)
            r["delay_checks"].append({
                "time_ps":t*1e12,"work_factor_real_imag":[factor.real,factor.imag],
                "factor_abs":abs(factor),"factor_phase_rad_if_visible":
                    float(np.angle(factor)) if abs(factor)>1e-10 else None,
                "baseline_full_430_mode_modulus":base_visibility,
                "active_full_430_mode_modulus":base_visibility*abs(factor),
                "Gaussian_detector_modulus_for_registered_work_noise":resolution,
                "two_candidate_amplitude_separation_with_detector":
                    base_visibility*(1-abs(factor))*resolution,
                "separate_completed_quench_return_energy_div_h_MHz":energy_increase/1e6})
        shift = cfg["equilibrium_odds_shift_MHz"]*1e6
        r["equilibrium_odds_ratio_multiplicative_change_for_60_MHz"] = math.exp(-h*shift/(kb*T))
        r["optimistic_asymptotic_shots_per_geometry_for_95pct_halfwidth_60_MHz"] = math.ceil(
            32*(1.95996398454005*kb*T/(h*shift))**2)
        rows.append(r)
    assert all(row["delay_checks"][2]["two_candidate_amplitude_separation_with_detector"] >
               2*cfg["characteristic_amplitude_measured_halfwidth"] for row in rows)
    return rounded({"frequency_GHz":f/1e9,"additional_battery_capacity_over_h_GHz":2*f/1e9,
                    "autonomous_battery_echo_same_timing":1.0,"rows":rows})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args=ap.parse_args()
    result=compute()
    if args.check:
        assert result==read(HERE/"independent_results.json")
        print("3763 two-charge contact, 430 thermal modes and finite work source verified")
    else:
        print(json.dumps(result,indent=2,allow_nan=False))
